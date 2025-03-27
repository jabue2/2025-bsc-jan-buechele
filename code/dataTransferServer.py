import asyncio
import websockets
import json
import time
import os
import sys

# Needed for import of functions from pipeline.py
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from code.pipelineCodeLaptop import fastWhisper, llm, kokoro

# --- Default Model Parameters ---
DEFAULT_WHISPER_MODEL = "distil-large-v3"
DEFAULT_LLM_MODEL = "llama3.1:8b"
DEFAULT_TTS_LANGUAGE = 'b'
DEFAULT_TTS_VOICE = 'af_heart'
TEMP_INPUT_AUDIO_PATH = "../data/received-files/input.wav"
TEMP_OUTPUT_AUDIO_PATH = "../data/received-files/response.wav" # Re-use path for output

async def handle_request(metadata, data):
    """Processes the request based on metadata and data."""
    start_time = time.time()
    print(f"Handling request: {metadata}")

    input_type = metadata.get("input_type")
    operation = metadata.get("operation")
    output_type_expected = metadata.get("output_type") # Client's expectation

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
    perf_times = {} # To store timing info

    try:
        # --- Input Handling ---
        if input_type == "audio":
            if not isinstance(data, bytes):
                raise ValueError("Expected bytes for input_type 'audio'")
            # Save audio temporarily to pass a path to fastWhisper
            if not os.path.exists(os.path.dirname(TEMP_INPUT_AUDIO_PATH)):
                os.makedirs(os.path.dirname(TEMP_INPUT_AUDIO_PATH))
            with open(TEMP_INPUT_AUDIO_PATH, "wb") as f:
                f.write(data)
            intermediate_data = TEMP_INPUT_AUDIO_PATH # Start with the path
            print(f"Received audio ({len(data)} bytes) saved to {TEMP_INPUT_AUDIO_PATH}")
        elif input_type == "text":
            if isinstance(data, bytes):
                intermediate_data = data.decode('utf-8') # Assume UTF-8
            elif isinstance(data, str):
                 intermediate_data = data
            else:
                 raise ValueError("Expected string or bytes for input_type 'text'")
            print(f"Received text: '{intermediate_data}'")
        else:
            raise ValueError(f"Invalid input_type: {input_type}")

        # --- Operation Execution ---
        current_data = intermediate_data
        current_type = input_type # 'audio' path or 'text' string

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
                final_output = f.read() # Read bytes to send back
            actual_output_type = "audio"
            perf_times['tts'] = time.time() - op_start_time
            # Clean up temp file? Or let kokoro manage its output? Assuming kokoro returns a path to be read.
            # If kokoro might reuse the same path, be careful. For now, let's assume it's safe to read and send.
            os.remove(audio_file_path) # Optional cleanup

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

        # --- Validation & Cleanup ---
        if actual_output_type != output_type_expected:
            print(f"Warning: Client expected '{output_type_expected}' but operation resulted in '{actual_output_type}'")
            # Decide if this is an error or just a warning. For now, proceed.

        if input_type == "audio" and os.path.exists(TEMP_INPUT_AUDIO_PATH):
             try: os.remove(TEMP_INPUT_AUDIO_PATH) # Clean up temp input audio
             except OSError as e: print(f"Warning: Could not remove temp input file {TEMP_INPUT_AUDIO_PATH}: {e}")


    except Exception as e:
        print(f"Error processing request: {e}")
        status = "error"
        error_message = str(e)
        final_output = None # Ensure no data is sent on error
        actual_output_type = None # No valid output type

    total_time = time.time() - start_time
    print(f"Request handled in {total_time:.4f}s. Status: {status}. Output type: {actual_output_type}. Timings: {perf_times}")

    # --- Prepare Response ---
    response_metadata = {
        "output_type": actual_output_type,
        "status": status,
        "error_message": error_message,
        "processing_time_sec": total_time,
        "perf_times": perf_times
    }
    if actual_output_type == "audio":
        response_metadata["format"] = "wav" # Assuming kokoro always outputs wav
        response_metadata["sample_rate"] = 24000 # Assuming kokoro's output rate
        # We could try reading the sample rate from the output file if needed

    response_data = None
    if status == "success" and final_output is not None:
        if actual_output_type == "text":
            response_data = final_output.encode('utf-8') # Encode text to bytes
        elif actual_output_type == "audio":
            response_data = final_output # Already bytes

    return response_metadata, response_data

async def audio_server(websocket):
    """Handles incoming websocket connections."""
    print(f"Client connected: {websocket.remote_address}")
    try:
        # 1. Receive Metadata
        message = await websocket.recv()
        if not isinstance(message, str):
            print("Error: Expected JSON metadata as first message, received bytes.")
            await websocket.close(code=1003, reason="Metadata expected")
            return
        metadata = json.loads(message)

        # 2. Receive Data (Audio bytes or Text bytes)
        data = await websocket.recv() # This could be bytes or text based on client

        # Handle based on input type specified in metadata
        input_type = metadata.get("input_type")
        if input_type == "audio" and not isinstance(data, bytes):
             print(f"Warning: Received non-bytes data but metadata specified input_type=audio. Type: {type(data)}")
             # Attempt to handle if possible, or close connection
             await websocket.close(code=1003, reason="Audio data must be sent as bytes")
             return
        elif input_type == "text" and isinstance(data, str):
             # If client sends text directly as string frame (less common for websockets, usually bytes)
             pass # Keep as string for handle_request
        elif input_type == "text" and isinstance(data, bytes):
             # More common: client sends text encoded as bytes
             pass # Let handle_request decode it
        elif input_type not in ["audio", "text"]:
             print(f"Error: Invalid input_type '{input_type}' in metadata.")
             await websocket.close(code=1003, reason="Invalid input_type in metadata")
             return

        # 3. Process Request
        response_metadata, response_data = await handle_request(metadata, data)

        # 4. Send Response Metadata
        await websocket.send(json.dumps(response_metadata))

        # 5. Send Response Data (if successful)
        if response_metadata["status"] == "success" and response_data is not None:
            await websocket.send(response_data)
        elif response_metadata["status"] == "error":
            print(f"Sending error status to client: {response_metadata['error_message']}")
            # No data frame sent on error


    except websockets.exceptions.ConnectionClosedOK:
        print(f"Client disconnected normally: {websocket.remote_address}")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"Client connection closed with error: {websocket.remote_address} - {e}")
    except json.JSONDecodeError:
        print("Error: Failed to decode JSON metadata.")
        await websocket.close(code=1003, reason="Invalid JSON metadata")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        # Try to inform the client if the connection is still open
        try:
            error_response = {"status": "error", "error_message": f"Server error: {e}", "output_type": None}
            await websocket.send(json.dumps(error_response))
        except:
            pass # Ignore if sending fails
        await websocket.close(code=1011, reason="Unexpected server error")
    finally:
        print(f"Connection closed for {websocket.remote_address}")


async def main():
    # Ensure the directory for received files exists
    if not os.path.exists("../data/received-files"):
        os.makedirs("../data/received-files")
        print("Created directory ../data/received-files")

    # Use 0.0.0.0 to listen on all available interfaces
    # Use localhost or 127.0.0.1 to listen only locally
    host = "0.0.0.0"
    port = 65454
    async with websockets.serve(audio_server, host, port, max_size=10 * 1024 * 1024):
        print(f"Server listening on ws://{host}:{port}")
        print(f"Service accessible on local network at ws://192.168.0.163:{port}") # Inform user
        await asyncio.Future()  # Run forever

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Server shutting down.")
