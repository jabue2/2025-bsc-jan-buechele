# Disclaimer: Partly created with the help of Gemini AI
import asyncio
import websockets
import json
import time
import os
import pynvml
import psutil
import code_directory.config as config

pynvml.nvmlInit()
_nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

# Needed for import of functions from pipelineCodeLaptop.py
project_root = config.project_root

from code_directory.server_code.pipelineCodeLaptop import fastWhisper, llm, kokoro
from code_directory.server_code.commandTranscriptionServer import handle_command_streaming_connection

# Default Model Parameters
TEMP_INPUT_AUDIO_PATH = config.TEMP_INPUT_AUDIO_PATH
TEMP_OUTPUT_AUDIO_PATH = config.TEMP_OUTPUT_AUDIO_PATH

# Global State
active_listeners = {}  # Dictionary to hold active listener sessions

# Detect PIDs
PYTHON_PID = os.getpid()
OLLAMA_PID = None
for p in psutil.process_iter(['pid','cmdline']):
    cmd = " ".join(p.info['cmdline'] or [])
    if 'ollama' in cmd.lower():
        OLLAMA_PID = p.info['pid']
        break


def _get_proc_gpu_mem(pid: int) -> int:
    """Return GPU memory (bytes) used by the given PID, or 0 if not found."""
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(_nvml_handle)
    except AttributeError:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses_v2(_nvml_handle)
    for pi in procs:
        if pi.pid == pid:
            return pi.usedGpuMemory
    return 0


async def handle_request(metadata, data):
    start_time = time.time()
    print(f"Handling request: {metadata}")

    # Unpack metadata
    input_type = metadata.get("input_type")
    operation = metadata.get("operation")
    output_type_expected = metadata.get("output_type")
    whisper_model_size = metadata.get("stt_model")
    llm_model = metadata.get("llm_model")
    tts_language = metadata.get("tts_language")
    tts_voice = metadata.get("tts_voice")
    conversation_history = metadata.get("conversation_history", [])

    status = "success"
    error_message = None
    perf_times = {}
    gpu_mem = {}
    prompt = ""
    llm_response = ""
    new_conversation_history = conversation_history

    async def perform_stt(audio_path):
        bp = _get_proc_gpu_mem(PYTHON_PID)
        t0 = time.time()
        text = fastWhisper(whisper_model_size, audio_path)
        perf_times['stt'] = time.time() - t0
        ap = _get_proc_gpu_mem(PYTHON_PID)
        # record max usage seen at either snapshot
        gpu_mem['stt_python_max'] = max(bp, ap)
        return text

    async def perform_llm(text_input):
        bp = _get_proc_gpu_mem(PYTHON_PID)
        bo = _get_proc_gpu_mem(OLLAMA_PID) if OLLAMA_PID else 0

        t0 = time.time()
        raw = llm(llm_model, text_input, new_conversation_history)
        perf_times['llm'] = time.time() - t0

        ap = _get_proc_gpu_mem(PYTHON_PID)
        ao = _get_proc_gpu_mem(OLLAMA_PID) if OLLAMA_PID else 0
        gpu_mem['llm_python_max'] = max(bp, ap)
        gpu_mem['llm_ollama_max'] = max(bo, ao)

        new_conversation_history.append({'role': 'user', 'content': text_input})
        new_conversation_history.append({'role': 'assistant', 'content': raw})
        return raw

    async def perform_tts(text_input):
        bp = _get_proc_gpu_mem(PYTHON_PID)
        t0 = time.time()
        audio_path = kokoro(tts_language, tts_voice, text_input)
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        perf_times['tts'] = time.time() - t0
        ap = _get_proc_gpu_mem(PYTHON_PID)
        gpu_mem['tts_python_max'] = max(bp, ap)
        os.remove(audio_path)
        return audio_bytes

    # Input handling
    if input_type == "audio":
        if not isinstance(data, bytes):
            raise ValueError("Expected bytes for input_type 'audio'")
        os.makedirs(os.path.dirname(TEMP_INPUT_AUDIO_PATH), exist_ok=True)
        with open(TEMP_INPUT_AUDIO_PATH, "wb") as f:
            f.write(data)
        current_data = TEMP_INPUT_AUDIO_PATH
    elif input_type == "text":
        if isinstance(data, bytes):
            current_data = data.decode('utf-8')
        else:
            current_data = data
    else:
        raise ValueError(f"Invalid input_type: {input_type}")

    # Define pipelines
    pipelines = {
        "stt": ["stt"],
        "llm": ["llm"],
        "tts": ["tts"],
        "stt_llm": ["stt", "llm"],
        "llm_tts": ["llm", "tts"],
        "stt_llm_tts": ["stt", "llm", "tts"],
    }
    if operation not in pipelines:
        raise ValueError(f"Unsupported operation: {operation}")

    actual_output_type = None

    # Execute pipeline
    for step in pipelines[operation]:
        if step == "stt":
            prompt = await perform_stt(current_data)
            current_data = prompt
            actual_output_type = "text"

        elif step == "llm":
            llm_raw = await perform_llm(current_data)
            llm_response = " ".join(llm_raw.splitlines())
            current_data = llm_raw
            actual_output_type = "text"

        elif step == "tts":
            audio_bytes = await perform_tts(current_data)
            current_data = audio_bytes
            actual_output_type = "audio"

    # Validation & Cleanup
    if input_type == "audio" and os.path.exists(TEMP_INPUT_AUDIO_PATH):
        os.remove(TEMP_INPUT_AUDIO_PATH)

    if actual_output_type != output_type_expected:
        print(f"Warning: Client expected '{output_type_expected}' but operation resulted in '{actual_output_type}'")

    total_time = time.time() - start_time
    print(
        f"Request handled in {total_time:.2f}s. Status: {status}. "
        f"Output type: {actual_output_type}. Timings: {perf_times}"
    )

    print(gpu_mem)

    # Prepare response
    response_metadata = {
        "output_type": actual_output_type,
        "status": status,
        "error_message": error_message,
        "processing_time_sec": total_time,
        "perf_times": perf_times,
        "prompt": prompt,
        "llm_response": llm_response,
        "conversation_history": new_conversation_history
    }
    if actual_output_type == "audio":
        response_metadata.update(format="wav", sample_rate=24000)

    if status == "success" and current_data is not None:
        if actual_output_type == "text":
            response_data = current_data.encode('utf-8')
        else:
            response_data = current_data
    else:
        response_data = None

    return response_metadata, response_data


# Handles new connections and routes them.
async def main_server_handler(websocket):
    global active_listeners
    listener_task = None
    try:
        # 1. Receive Initial Message
        message = await websocket.recv()
        metadata = json.loads(message)
        operation = metadata.get("operation")

        # 2. Route Operation
        if operation == "start_command_transcription":
            print(f"Routing connection {websocket.remote_address} to command streaming handler.")
            listener_task = asyncio.create_task(
                handle_command_streaming_connection(websocket, metadata, active_listeners)
            )
            await listener_task

        elif operation in ["stt", "llm", "tts", "stt_llm", "llm_tts", "stt_llm_tts"]:
            print(f"Handling stateless operation '{operation}' for {websocket.remote_address}")
            data = await websocket.recv()  # Receive the data payload
            response_metadata, response_data = await handle_request(metadata, data)
            await websocket.send(json.dumps(response_metadata))
            if response_metadata.get("status") == "success" and response_data is not None:
                await websocket.send(response_data)
            await websocket.close(code=1000, reason="Stateless operation complete")
        else:
            await websocket.send(json.dumps({"status": "error", "message": f"Unknown operation: {operation}"}))
            await websocket.close(code=1003, reason="Unknown operation")

    except websockets.exceptions.ConnectionClosedOK:
        print(f"Connection closed OK by client: {websocket.remote_address}")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"Connection closed with error: {websocket.remote_address} - {e}")
    except asyncio.CancelledError:
        print(f"Main handler task cancelled for {websocket.remote_address}")
        if listener_task and not listener_task.done(): listener_task.cancel()
        if websocket.open: await websocket.close(1001, "Server shutdown or cancellation")
    except Exception as e:
        print(f"Unexpected error in main handler for {websocket.remote_address}: {e}")
        if websocket.open:
            try:
                await websocket.send(json.dumps({"status": "error", "message": f"Unexpected server error: {e}"}))
            except Exception:
                pass
            await websocket.close(code=1011, reason="Unexpected server error")
    finally:
        if listener_task and not listener_task.done():
            print(f"Main handler exiting, cancelling listener task for {websocket.remote_address}")
            listener_task.cancel()
        print(f"Main handler finished for {websocket.remote_address}")


async def main():
    if not os.path.exists(os.path.join(project_root, "data/received-files")):
        os.makedirs(os.path.join(project_root, "data/received-files"))
        print("Created directory data/received-files")

    host = "0.0.0.0"
    port = 65454
    server = await websockets.serve(main_server_handler, host, port, max_size=5 * 1024 * 1024)
    print(f"Server listening on ws://{host}:{port}")
    try:
        await asyncio.Future()
    except asyncio.CancelledError:
        print("Server main task cancelled.")
    finally:
        server.close()
        await server.wait_closed()
        print("WebSocket server closed.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Server shutting down.")
