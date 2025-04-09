# Disclaimer: Partly created with the help of Gemini AI
import asyncio
import websockets
import json
import time
import os
import sys

# Needed for import of functions from pipelineCodeLaptop.py
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pipelineCodeLaptop import fastWhisper, llm, kokoro
from keywordListenerServer import handle_keyword_listener_connection

# Default Model Parameters
DEFAULT_WHISPER_MODEL = "distil-large-v3"
DEFAULT_LLM_MODEL = "llama3.1:8b"
DEFAULT_TTS_LANGUAGE = 'b'
DEFAULT_TTS_VOICE = 'af_heart'
TEMP_INPUT_AUDIO_PATH = "../../data/received-files/input.wav"
TEMP_OUTPUT_AUDIO_PATH = "../../data/received-files/response.wav"

# --- Global State ---
active_listeners = {}  # Dictionary to hold active listener sessions


# Processes the request based on its metadata and data.
async def handle_request(metadata, data):
    start_time = time.time()
    print(f"Handling request: {metadata}")

    input_type = metadata.get("input_type")
    operation = metadata.get("operation")
    output_type_expected = metadata.get("output_type")

    # Get model parameters from metadata or use defaults
    whisperModelSize = metadata.get("stt_model", DEFAULT_WHISPER_MODEL)
    llmModel = metadata.get("llm_model", DEFAULT_LLM_MODEL)
    ttsLanguage = metadata.get("tts_language", DEFAULT_TTS_LANGUAGE)
    ttsVoice = metadata.get("tts_voice", DEFAULT_TTS_VOICE)

    intermediate_data = None
    final_output = None
    actual_output_type = None
    status = "success"
    error_message = None
    perf_times = {}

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
        current_type = input_type  # 'audio' or 'text'

        op_start_time = time.time()

        if operation == "stt":
            if current_type != "audio": raise ValueError("STT operation requires audio input")
            final_output = fastWhisper(whisperModelSize, current_data)
            actual_output_type = "text"
            perf_times['stt'] = time.time() - op_start_time
        elif operation == "llm":
            if current_type != "text": raise ValueError("LLM operation requires text input")
            final_output = llm(llmModel, current_data)
            actual_output_type = "text"
            perf_times['llm'] = time.time() - op_start_time
        elif operation == "tts":
            if current_type != "text": raise ValueError("TTS operation requires text input")
            audio_file_path = kokoro(ttsLanguage, ttsVoice, current_data)
            with open(audio_file_path, "rb") as f:
                final_output = f.read()
            actual_output_type = "audio"
            perf_times['tts'] = time.time() - op_start_time
            os.remove(audio_file_path)

        elif operation == "stt_llm":
            if current_type != "audio": raise ValueError("STT_LLM operation requires audio input")
            stt_start = time.time()
            text_result = fastWhisper(whisperModelSize, current_data)
            perf_times['stt'] = time.time() - stt_start
            llm_start = time.time()
            final_output = llm(llmModel, text_result)
            perf_times['llm'] = time.time() - llm_start
            actual_output_type = "text"
        elif operation == "llm_tts":
            if current_type != "text": raise ValueError("LLM_TTS operation requires text input")
            llm_start = time.time()
            llm_result = llm(llmModel, current_data)
            perf_times['llm'] = time.time() - llm_start
            tts_start = time.time()
            audio_file_path = kokoro(ttsLanguage, ttsVoice, llm_result)
            with open(audio_file_path, "rb") as f:
                final_output = f.read()
            perf_times['tts'] = time.time() - tts_start
            actual_output_type = "audio"
        elif operation == "stt_llm_tts":
            if current_type != "audio": raise ValueError("STT_LLM_TTS operation requires audio input")
            stt_start = time.time()
            text_result = fastWhisper(whisperModelSize, current_data)
            perf_times['stt'] = time.time() - stt_start
            llm_start = time.time()
            llm_result = llm(llmModel, text_result)
            perf_times['llm'] = time.time() - llm_start
            tts_start = time.time()
            audio_file_path = kokoro(ttsLanguage, ttsVoice, llm_result)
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
            os.remove(TEMP_INPUT_AUDIO_PATH)  # Clean up temp input audio

    except Exception as e:
        print(f"Error processing request: {e}")
        status = "error"
        error_message = str(e)
        final_output = None  # Ensure no data is sent on error
        actual_output_type = None  # No valid output type

    total_time = time.time() - start_time
    print(
        f"Request handled in {total_time:.2f}s. Status: {status}. Output type: {actual_output_type}. Timings: {perf_times}")

    # Prepare Response
    response_metadata = {
        "output_type": actual_output_type,
        "status": status,
        "error_message": error_message,
        "processing_time_sec": total_time,
        "perf_times": perf_times
    }
    if actual_output_type == "audio":
        response_metadata["format"] = "wav"
        response_metadata["sample_rate"] = 24000

    response_data = None
    if status == "success" and final_output is not None:
        if actual_output_type == "text":
            response_data = final_output.encode('utf-8')  # Encode text to bytes
        elif actual_output_type == "audio":
            response_data = final_output

    return response_metadata, response_data


# --- Main WebSocket Handler ---
async def main_server_handler(websocket):
    """Handles new connections and routes them."""
    global active_listeners
    listener_task = None  # Keep track if we spawn a listener task

    try:
        # 1. Receive Initial Message
        message = await websocket.recv()
        if not isinstance(message, str):
            await websocket.close(code=1003, reason="JSON Metadata expected first")
            return
        metadata = json.loads(message)
        operation = metadata.get("operation")

        # 2. Route Operation
        if operation == "start_keyword_listen":
            # Start the dedicated handler in a new task.
            # This task will manage the websocket connection lifecycle for the listener.
            print(f"Routing connection {websocket.remote_address} to keyword listener handler.")
            # Pass the active_listeners dict so the handler can manage its entry
            listener_task = asyncio.create_task(
                handle_keyword_listener_connection(websocket, metadata, active_listeners)
            )
            # The main_server_handler's job for this connection is now done.
            # It awaits the listener_task only to catch potential early errors during setup.
            await listener_task  # Wait for the task to complete or raise exception

        elif operation in ["stt", "llm", "tts", "stt_llm", "llm_tts", "stt_llm_tts"]:
            # Handle stateless operations directly
            print(f"Handling stateless operation '{operation}' for {websocket.remote_address}")
            data = await websocket.recv()  # Receive the data payload
            response_metadata, response_data = await handle_request(metadata, data)
            await websocket.send(json.dumps(response_metadata))
            if response_metadata.get("status") == "success" and response_data is not None:
                await websocket.send(response_data)
            # Close after handling stateless request
            await websocket.close(code=1000, reason="Stateless operation complete")
        else:
            # Unknown operation
            await websocket.send(json.dumps({"status": "error", "message": f"Unknown operation: {operation}"}))
            await websocket.close(code=1003, reason="Unknown operation")

    except json.JSONDecodeError:
        print(f"[{websocket.remote_address}] Invalid JSON received.")
        if websocket.open: await websocket.close(code=1003, reason="Invalid JSON")
    except websockets.exceptions.ConnectionClosedOK:
        print(f"Connection closed OK by client: {websocket.remote_address}")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"Connection closed with error: {websocket.remote_address} - {e}")
    except asyncio.CancelledError:
        print(f"Main handler task cancelled for {websocket.remote_address}")
        # If cancelled externally, ensure associated listener task is also cancelled
        if listener_task and not listener_task.done(): listener_task.cancel()
        if websocket.open: await websocket.close(1001, "Server shutdown or cancellation")
    except Exception as e:
        print(f"Unexpected error in main handler for {websocket.remote_address}: {e}")
        if websocket.open:
            try:
                await websocket.send(json.dumps({"status": "error", "message": f"Unexpected server error: {e}"}))
            except Exception:
                pass  # Ignore if send fails
            await websocket.close(code=1011, reason="Unexpected server error")
    finally:
        # Final check: If a listener task was created but the main handler exits
        # for some reason, ensure the listener task is cleaned up.
        # The finally block in handle_keyword_listener_connection should handle
        # removal from the dict, but we ensure cancellation here.
        if listener_task and not listener_task.done():
            print(f"Main handler exiting, cancelling listener task for {websocket.remote_address}")
            listener_task.cancel()
        # Note: The active_listeners dict cleanup happens *within* the
        # handle_keyword_listener_connection's finally block.
        print(f"Main handler finished for {websocket.remote_address}")


async def main():
    if not os.path.exists("../../data/received-files"):
        os.makedirs("../../data/received-files")
        print("Created directory ../../data/received-files")

    host = "0.0.0.0"
    port = 65454
    server = await websockets.serve(main_server_handler, host, port, max_size=5 * 1024 * 1024)
    print(f"Server listening on ws://{host}:{port}")
    try:
        await asyncio.Future()  # Run forever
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
