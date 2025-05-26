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


# Processes the request based on its metadata and data.
async def handle_request(metadata, data):
    start_time = time.time()
    print(f"Handling request: {metadata}")

    input_type = metadata.get("input_type")
    operation = metadata.get("operation")
    output_type_expected = metadata.get("output_type")

    # Get model parameters from metadata
    whisper_model_size = metadata.get("stt_model")
    llm_model = metadata.get("llm_model")
    tts_language = metadata.get("tts_language")
    tts_voice = metadata.get("tts_voice")

    conversation_history = metadata.get("conversation_history")

    status = "success"
    error_message = None
    perf_times = {}
    prompt = ""
    llm_response = ""
    new_conversation_history = []

    try:
        # Input Handling
        if input_type == "audio":
            if not isinstance(data, bytes):
                raise ValueError("Expected bytes for input_type 'audio'")
            # Save audio temporarily to pass a path to fastWhisper
            if not os.path.exists(os.path.dirname(TEMP_INPUT_AUDIO_PATH)):
                os.makedirs(os.path.dirname(TEMP_INPUT_AUDIO_PATH))
            with open(TEMP_INPUT_AUDIO_PATH, "wb") as f:
                f.write(data)
            intermediate_data = TEMP_INPUT_AUDIO_PATH
            print(f"Received audio ({len(data)} bytes) saved to {TEMP_INPUT_AUDIO_PATH}")
        elif input_type == "text":
            if isinstance(data, bytes):
                intermediate_data = data.decode('utf-8')
            elif isinstance(data, str):
                intermediate_data = data
            else:
                raise ValueError("Expected string or bytes for input_type 'text'")
            print(f"Received text: '{intermediate_data}'")
        else:
            raise ValueError(f"Invalid input_type: {input_type}")

        # Operation Execution
        current_data = intermediate_data
        current_type = input_type

        op_start_time = time.time()

        if operation == "stt":
            if current_type != "audio": raise ValueError("STT operation requires audio input")
            final_output = fastWhisper(whisper_model_size, current_data)
            actual_output_type = "text"
            prompt = final_output
            perf_times['stt'] = time.time() - op_start_time
        elif operation == "llm":
            if current_type != "text": raise ValueError("LLM operation requires text input")
            final_output = llm(llm_model, current_data, conversation_history)
            actual_output_type = "text"
            llm_response_cleaned = ' '.join(final_output.splitlines())

            new_conversation_history = conversation_history
            new_conversation_history.append({'role': 'user', 'content': current_data})
            new_conversation_history.append({'role': 'assistant', 'content': final_output})

            llm_response = llm_response_cleaned
            perf_times['llm'] = time.time() - op_start_time
        elif operation == "tts":
            if current_type != "text": raise ValueError("TTS operation requires text input")
            audio_file_path = kokoro(tts_language, tts_voice, current_data)
            with open(audio_file_path, "rb") as f:
                final_output = f.read()
            actual_output_type = "audio"
            perf_times['tts'] = time.time() - op_start_time
            os.remove(audio_file_path)

        elif operation == "stt_llm":
            if current_type != "audio": raise ValueError("STT_LLM operation requires audio input")
            stt_start = time.time()
            text_result = fastWhisper(whisper_model_size, current_data)
            perf_times['stt'] = time.time() - stt_start
            llm_start = time.time()
            final_output = llm(llm_model, text_result, conversation_history)
            prompt = text_result
            llm_response_cleaned = ' '.join(final_output.splitlines())

            new_conversation_history = conversation_history
            new_conversation_history.append({'role': 'user', 'content': text_result})
            new_conversation_history.append({'role': 'assistant', 'content': final_output})

            llm_response = llm_response_cleaned
            perf_times['llm'] = time.time() - llm_start
            actual_output_type = "text"
        elif operation == "llm_tts":
            if current_type != "text": raise ValueError("LLM_TTS operation requires text input")
            llm_start = time.time()
            llm_result = llm(llm_model, current_data, conversation_history)
            llm_response_cleaned = ' '.join(llm_result.splitlines())

            new_conversation_history = conversation_history
            new_conversation_history.append({'role': 'user', 'content': current_data})
            new_conversation_history.append({'role': 'assistant', 'content': llm_result})

            llm_response = llm_response_cleaned
            perf_times['llm'] = time.time() - llm_start
            tts_start = time.time()
            audio_file_path = kokoro(tts_language, tts_voice, llm_result)
            with open(audio_file_path, "rb") as f:
                final_output = f.read()
            perf_times['tts'] = time.time() - tts_start
            actual_output_type = "audio"
        elif operation == "stt_llm_tts":
            if current_type != "audio": raise ValueError("STT_LLM_TTS operation requires audio input")
            stt_start = time.time()
            text_result = fastWhisper(whisper_model_size, current_data)
            prompt = text_result
            perf_times['stt'] = time.time() - stt_start
            llm_start = time.time()
            llm_result = llm(llm_model, text_result, conversation_history)
            llm_response_cleaned = ' '.join(llm_result.splitlines())

            new_conversation_history = conversation_history
            new_conversation_history.append({'role': 'user', 'content': text_result})
            new_conversation_history.append({'role': 'assistant', 'content': llm_result})

            llm_response = llm_response_cleaned
            perf_times['llm'] = time.time() - llm_start
            tts_start = time.time()
            audio_file_path = kokoro(tts_language, tts_voice, llm_result)
            with open(audio_file_path, "rb") as f:
                final_output = f.read()
            perf_times['tts'] = time.time() - tts_start
            actual_output_type = "audio"
        else:
            raise ValueError(f"Unsupported operation: {operation}")

        # Validation & Cleanup
        if actual_output_type != output_type_expected:
            print(f"Warning: Client expected '{output_type_expected}' but operation resulted in '{actual_output_type}'")

        if input_type == "audio" and os.path.exists(TEMP_INPUT_AUDIO_PATH):
            os.remove(TEMP_INPUT_AUDIO_PATH)

    except Exception as e:
        print(f"Error processing request: {e}")
        status = "error"
        error_message = str(e)
        final_output = None
        actual_output_type = None

    total_time = time.time() - start_time
    print(
        f"Request handled in {total_time:.2f}s. Status: {status}. Output type: {actual_output_type}. Timings: {perf_times}")

    # Prepare Response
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
        response_metadata["format"] = "wav"
        response_metadata["sample_rate"] = 24000

    response_data = None
    if status == "success" and final_output is not None:
        if actual_output_type == "text":
            response_data = final_output.encode('utf-8')
        elif actual_output_type == "audio":
            response_data = final_output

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
