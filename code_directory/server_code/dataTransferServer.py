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
active_listeners = {}

tts_baseline = 0

def _get_compute_procs():
    """
    Returns a list of NVML process structs for all compute processes
    on GPU 0.
    """
    try:
        return pynvml.nvmlDeviceGetComputeRunningProcesses(_nvml_handle)
    except AttributeError:
        return pynvml.nvmlDeviceGetComputeRunningProcesses_v2(_nvml_handle)

def get_ollama_gpu_mb() -> float:
    """
    Scans all NVML compute processes and sums the GPU memory (in MB)
    of those whose OS process name or cmdline contains 'ollama'.
    """
    mb = 0
    for pi in _get_compute_procs():
        pid = pi.pid
        try:
            p = psutil.Process(pid)
            name = p.name().lower()
            cmd  = " ".join(p.cmdline() or []).lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

        if "ollama" in name or "ollama" in cmd:
            mb += pi.usedGpuMemory / (1024**2)
    return mb

async def handle_request(metadata, data):
    """
    Handles asynchronous processing of STT, TTS, or LLM operations.
    This function executes a pipeline based on provided metadata, supporting audio or text input/output formats.

    :param metadata: Dictionary containing instructions for the request,
    including operation type, models, and I/O formats.
    :param data: Input data for the request (audio bytes for 'audio' input, string/bytes for 'text').
    :return: Tuple: response metadata dictionary (status, timings, output info) and processed data matching output type.
    """
    global tts_baseline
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
    tts_delta = 0
    llm_delta = 0
    ollama_memory = 0
    prompt = ""
    llm_response = ""
    new_conversation_history = conversation_history

    async def perform_stt(audio_path):
        """
        Handles incoming asynchronous requests by processing metadata and data.
        It performs Speech-to-Text (STT) operations using fastWhisper on provided audio
        and records STT performance time.

        :param metadata: Request metadata.
        :param data: Input data for the request (e.g., audio content).
        :return: Result of the STT operation or other processed output.
        """
        t0 = time.time()
        text = fastWhisper(whisper_model_size, audio_path)
        perf_times['stt'] = time.time() - t0
        return text

    async def perform_llm(text_input):
        """
        Processes an incoming request to the model, utilizing a nested asynchronous function for LLM calls.
        It tracks performance metrics and updates the conversation history based on user and assistant interactions.

        :param metadata: Request metadata.
        :param data: Input data for the request.
        :returns: None
        """
        t0 = time.time()
        raw, llm_delta = llm(llm_model, text_input, new_conversation_history)
        perf_times['llm'] = time.time() - t0
        new_conversation_history.append({'role': 'user', 'content': text_input})
        new_conversation_history.append({'role': 'assistant', 'content': raw})
        ollama_memory = get_ollama_gpu_mb()
        return raw, llm_delta / (1024**2), ollama_memory

    async def perform_tts(text_input):
        """
        Handles text-to-speech (TTS) processing, returning corresponding audio data.
        It processes text input, generates audio via the TTS engine, and tracks performance timings and memory usage.

        :param metadata: TTS request metadata for processing.
        :param data: Input data with TTS processing parameters.
        :return: Coroutine that performs TTS processing.
        """
        global tts_baseline
        t0 = time.time()
        audio_path, generate_delta, baseline = kokoro(tts_language, tts_voice, text_input)
        if baseline != 0:
            tts_baseline = baseline / (1024**2)
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()
        perf_times['tts'] = time.time() - t0
        os.remove(audio_path)
        return audio_bytes, generate_delta / (1024**2)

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
            llm_raw, llm_delta, ollama_memory = await perform_llm(current_data)
            llm_response = " ".join(llm_raw.splitlines())
            current_data = llm_raw
            actual_output_type = "text"

        elif step == "tts":
            audio_bytes, tts_delta = await perform_tts(current_data)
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

    # Prepare response
    response_metadata = {
        "output_type": actual_output_type,
        "status": status,
        "error_message": error_message,
        "processing_time_sec": total_time,
        "perf_times": perf_times,
        "prompt": prompt,
        "llm_response": llm_response,
        "conversation_history": new_conversation_history,
        "tts_baseline": tts_baseline,
        "tts_delta": tts_delta,
        "llm_delta": llm_delta,
        "ollama_memory": ollama_memory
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


async def main_server_handler(websocket):
    """
    Handles incoming WebSocket connections to manage various operations such as
    command transcription, stateless operations, and error handling. This function
    acts as the main entry point for processing WebSocket requests, routing them
    appropriately, and ensuring proper connection management. The function is
    capable of handling client-initiated closures, unexpected errors, and task
    cancellation.

    :param websocket: Incoming WebSocket connection object representing a client.
    """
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
    """
    This asynchronous function serves as the entry point for running a WebSocket server that listens on a specified host
    and port. It ensures that the required directory structure is created before initializing the server. The server
    handles WebSocket connections using a provided handler function. Upon termination, it gracefully shuts down the
    server and cleans up resources.
    """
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
