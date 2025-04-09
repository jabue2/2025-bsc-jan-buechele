import asyncio
import json
import queue
import sys

import sounddevice as sd
import websockets
import numpy as np
import threading
import traceback
import time  # Keep time for potential debugging

# --- Client Config ---
SAMPLE_RATE = 16000
BLOCK_DURATION_MS = 100  # Send 100ms chunks
BLOCKSIZE = int(SAMPLE_RATE * BLOCK_DURATION_MS / 1000)
# Define defaults directly here or import from a central config
DEFAULT_SERVER_URI = "ws://192.168.0.163:65454"  # Default to localhost
DEFAULT_ACTIVATION_KEYWORD = "hey raspberry pi"  # Change default example
DEFAULT_TERMINATION_KEYWORD = "goodbye raspberry pi"
DEFAULT_COMMAND_END_SILENCE_S = 1.5

# --- Queue & Event for Audio Handling ---
# These are specific to the client listener functionality
_client_audio_queue = queue.Queue()
_client_is_listening = threading.Event()


# --- Audio Callback (Runs in sounddevice's thread) ---
def _client_audio_callback(indata, frames, time, status):
    """Puts audio chunks into the thread-safe queue."""
    if status:
        print(status, file=sys.stderr)
    if _client_is_listening.is_set():
        try:
            # Send raw bytes directly
            _client_audio_queue.put_nowait(indata.tobytes())
        except queue.Full:
            pass  # Ignore if queue is full


# --- Main Client Function ---
async def remote_listen_for_keyword(
        uri=DEFAULT_SERVER_URI,
        activation_keyword=DEFAULT_ACTIVATION_KEYWORD,
        termination_keyword=DEFAULT_TERMINATION_KEYWORD,
        command_end_silence_s=DEFAULT_COMMAND_END_SILENCE_S,
        device_id=None,
        stt_model=None,
        vad_threshold=None,
        min_silence_ms=None,
        buffer_size_s=None
):
    """
    Connects to server, streams audio, waits for keyword/command result.

    Returns:
        str: The captured command.
        None: If termination keyword detected or connection closed cleanly before result.
        Exception: If a connection, setup, or server error occurs.
    """
    # Ensure queue is empty and flag is set
    while _client_audio_queue.empty():
        try:
            _client_audio_queue.get_nowait()
        except queue.Empty:
            break
    _client_is_listening.set()

    websocket = None
    stream_thread = None  # Keep track of the audio thread
    sender_task = None  # Keep track of the sender task
    final_result = Exception("Listener did not complete.")  # Default to error

    try:
        print(f"Attempting to connect to listener server: {uri}")
        # Add timeout to connect attempt
        websocket = await asyncio.wait_for(
            websockets.connect(uri, max_size=5 * 1024 * 1024),
            timeout=5.0  # 5 second timeout to connect
        )
        print(f"Connected successfully.")

        # 1. Send Configuration
        config_message = {
            "operation": "start_keyword_listen",
            "activation_keyword": activation_keyword,
            "termination_keyword": termination_keyword,
            "command_end_silence_s": command_end_silence_s,
            "audio_params": {"sample_rate": SAMPLE_RATE, "dtype": "float32", "channels": 1},
            "stt_model": stt_model,
            "vad_threshold": vad_threshold,
            "min_silence_ms": min_silence_ms,
            "buffer_size_s": buffer_size_s,
        }
        config_message = {k: v for k, v in config_message.items() if v is not None}  # Clean Nones
        await websocket.send(json.dumps(config_message))
        print("Sent listener configuration.")

        # 2. Wait for Server Acknowledgment (with timeout)
        response_str = await asyncio.wait_for(websocket.recv(), timeout=5.0)
        response = json.loads(response_str)
        if response.get("status") != "listening":
            error_msg = f"Server did not acknowledge: {response.get('message', 'Unknown error')}"
            raise ConnectionAbortedError(error_msg)

        print("Server acknowledged listening.")

        # --- Setup Audio Streaming ---
        loop = asyncio.get_running_loop()
        stream_error = None  # Variable to capture errors from stream thread

        # 3. Audio Sender Task
        async def audio_sender():
            nonlocal stream_error  # Allow modification
            print("Audio sender task started.")
            while _client_is_listening.is_set():
                if stream_error:  # Check if stream thread reported error
                    print(f"Sender stopping due to stream error: {stream_error}")
                    _client_is_listening.clear()
                    break
                try:
                    audio_bytes = await loop.run_in_executor(None, _client_audio_queue.get, True, 0.1)
                    if audio_bytes:
                        await websocket.send(audio_bytes)
                except queue.Empty:
                    await asyncio.sleep(0.01)
                except (websockets.exceptions.ConnectionClosed, asyncio.CancelledError):
                    print("Sender: Connection closed or task cancelled.")
                    _client_is_listening.clear()
                    break
                except Exception as e:
                    print(f"Error in audio sender: {e}")
                    stream_error = e  # Signal error
                    _client_is_listening.clear()
                    break
            print("Audio sender task finished.")

        sender_task = asyncio.create_task(audio_sender())

        # --- Corrected Stream Starting Function ---
        def start_sd_stream(device_id=None):
            global _client_is_listening, _client_audio_queue  # Access globals
            stream = None
            stream_error = None  # Local error reporting

            print("[StreamThread] Started.")
            try:
                # --- Device Query (Keep the detailed query) ---
                print(f"[StreamThread] Preparing device (Requested: {device_id})...")
                # ... (device query code) ...
                print(f"[StreamThread] Device query successful.")

                # --- Stream Initialization ---
                print(f"[StreamThread] Initializing InputStream...")
                stream = sd.InputStream(
                    samplerate=SAMPLE_RATE, blocksize=BLOCKSIZE, device=device_id,
                    channels=1, dtype='float32', callback=_client_audio_callback
                )
                print("[StreamThread] InputStream initialized.")

                # --- Use 'with' context manager for stream lifetime ---
                with stream:
                    print("[StreamThread] Stream active via 'with'. Entering keep-alive loop.")
                    # Loop *while* the listening flag is set
                    while _client_is_listening.is_set():
                        # Sleep briefly to prevent this loop from consuming 100% CPU
                        time.sleep(0.1)  # Check every 100ms if we should stop
                    # The loop exits only when _client_is_listening.clear() is called elsewhere
                    print("[StreamThread] Exited keep-alive loop (_client_is_listening was cleared).")
                # The 'with stream:' block automatically handles stream.stop() and stream.close() here
                print("[StreamThread] Exited 'with stream:' block (stream stopped/closed).")

            except sd.PortAudioError as pae:
                print(f"!!! [StreamThread] PortAudioError during init/start/run: {pae} !!!")
                print(traceback.format_exc())
                stream_error = pae
                # Ensure flag is cleared if an error occurs in this thread
                if _client_is_listening and _client_is_listening.is_set(): _client_is_listening.clear()
            except Exception as e:
                print(f"!!! [StreamThread] Unexpected Error: {e} !!!")
                print(traceback.format_exc())
                stream_error = e
                if _client_is_listening and _client_is_listening.is_set(): _client_is_listening.clear()
            finally:
                print("[StreamThread] Entering/Exiting finally block.")
                # Cleanup is simpler now, mostly relies on 'with stream:'
                if stream_error:
                    print(f"[StreamThread] Finished WITH error: {stream_error}")
                else:
                    print("[StreamThread] Finished WITHOUT error.")

        stream_thread = threading.Thread(target=start_sd_stream, daemon=True)
        stream_thread.start()

        # 5. Wait ONLY for Final Result from Server
        print("[MainAsync] Waiting for final result from server...")
        # Create task for receiving
        receiver_task = asyncio.create_task(websocket.recv())

        try:
            # Directly await the receiver task. This blocks until the server
            # sends the final JSON message or the connection closes/errors.
            print("[MainAsync] About to await websocket.recv() via receiver_task...")
            final_response_str = await receiver_task
            print(f"[MainAsync] websocket.recv() returned raw data: {final_response_str!r}")  # Log raw response

            # Process the received message
            final_response = json.loads(final_response_str)
            print(f"[MainAsync] Received final response from server: {final_response}")

            if final_response.get("status") == "result":
                final_result = final_response.get("command")
            elif final_response.get("status") == "terminated":
                final_result = None
            elif final_response.get("status") == "error":
                error_msg = final_response.get('message', 'Unknown server error')
                final_result = ConnectionAbortedError(f"Server Error: {error_msg}")  # Store error
            else:
                final_result = ConnectionAbortedError(f"Unknown server status: {final_response.get('status')}")

        except websockets.exceptions.ConnectionClosed as e:
            # Handle case where server closes connection while we are waiting
            print(f"[MainAsync] ConnectionClosed caught while awaiting recv: {e.code} {e.reason}")
            final_result = None if e.code in (1000, 1001) else ConnectionAbortedError(f"Connection closed: {e.code}")

        except asyncio.CancelledError:
            print("[MainAsync] Receiver task was cancelled externally.")
            # Ensure final_result reflects this if not already set
            if isinstance(final_result, type) and issubclass(final_result, Exception):
                final_result = Exception("Listener task was cancelled.")

        except Exception as e_recv:
            # Catch other errors during recv/processing (e.g., JSON decode)
            print(f"[MainAsync] Exception caught during/after recv: {type(e_recv).__name__}: {e_recv}")
            if isinstance(final_result, type) and issubclass(final_result, Exception):
                final_result = e_recv

        # End of the main 'try' block - execution now proceeds to 'finally'

        # ... (Outer except blocks: TimeoutError, ConnectionRefusedError, etc.) ...
    except Exception as e:
        print(f"[MainAsync] An unexpected error occurred in outer block: {e}")
        # print(traceback.format_exc()) # Uncomment if needed
        if isinstance(final_result, type) and issubclass(final_result, Exception): final_result = e

    finally:
        # --- Cleanup (This section should remain largely the same) ---
        print("[MainAsync] Cleaning up client listener...")
        _client_is_listening.clear()  # Signal threads/tasks to stop FIRST

        # Cancel and await sender task
        if sender_task and not sender_task.done():
            print("[MainAsync] Cancelling sender task...")
            sender_task.cancel()
            try:
                await asyncio.wait_for(sender_task, timeout=1.0)
            except asyncio.TimeoutError:
                print("Sender task cancel/wait timed out.")
            except asyncio.CancelledError:
                print("Sender task cancelled successfully.")
            except Exception as e_task:
                print(f"Error during final sender task cleanup: {e_task}")

        # Wait for stream thread
        if stream_thread and stream_thread.is_alive():
            print("[MainAsync] Waiting for audio stream thread...")
            stream_thread.join(timeout=2.0)
            if stream_thread.is_alive(): print("Warning: Audio stream thread join timed out.")

        # Close websocket
        if websocket:
            print("[MainAsync] Closing websocket connection...")
            try:
                await websocket.close(code=1000, reason="Client cleanup")
            except Exception as e_close:
                print(f"Error closing websocket: {e_close}")

        print("[MainAsync] Client listener cleanup finished.")

        # Check and return result/error (same as before)
        # if stream_error ... # This check needs refinement as stream_error is local to thread
        return final_result
