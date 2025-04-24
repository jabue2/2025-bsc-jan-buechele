import asyncio
import json
import queue
import sys
import sounddevice as sd
import websockets
import threading
import time
import numpy as np
from collections import deque # Efficient for pre-wakeword buffer
from openwakeword.model import Model as WakewordModel


# Configuration
SAMPLE_RATE = 16000
# OWW often works well with 80ms chunks (1280 samples)
# Let's use a blocksize suitable for OWW
OWW_EXPECTED_CHUNK_SIZE = 1280 # samples
BLOCKSIZE = OWW_EXPECTED_CHUNK_SIZE # Use OWW preferred size
# BLOCK_DURATION_MS = BLOCKSIZE * 1000 / SAMPLE_RATE # ~80ms

# --- Audio Handling ---
_thread_to_async_audio_queue = queue.Queue(maxsize=100) # From audio thread to main loop
_client_is_listening = threading.Event() # Controls the audio callback thread

# This runs in a separate thread (managed by sounddevice).
def _audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    if _client_is_listening.is_set():
        try:
            _thread_to_async_audio_queue.put_nowait(indata.copy())
        except queue.Full:
            pass

# Listens locally for a wakeword using OWW (int16), then connects to a server
# to stream audio (converted to float32) for command transcription by Whisper.
async def listen_oww_remote_transcribe(
    uri: str,                      # WebSocket server address
    onnx_wakeword_path: str,       # Path to OWW .onnx model
    oww_activation_keyword: str,   # Logical name OWW uses for the keyword
    oww_threshold: float = 0.5,    # Confidence threshold for OWW
    pre_buffer_duration_s: float = 0.75, # How much audio (in s) to keep before wakeword
    termination_keyword: str = "stop", # Keyword for server to detect termination
    command_end_silence_s: float = 1.0, # Silence duration for server to detect end
    stt_model: str = "base.en",    # Whisper model for server (server needs to support)
    vad_threshold: float = 0.5,    # VAD threshold for server
    min_silence_ms: int = 100,     # Min silence duration for server VAD
    buffer_size_s: int = 30        # Max buffer size on server (if applicable)
):
    global _client_is_listening, _thread_to_async_audio_queue

    # State Variables
    STATE_WAITING_FOR_KEYWORD = 0
    STATE_SENDING_COMMAND = 1
    current_state = STATE_WAITING_FOR_KEYWORD

    # Initialize Models and Buffers
    print(f"Loading OWW model: {onnx_wakeword_path} (Keyword: '{oww_activation_keyword}')")
    oww_model = WakewordModel(wakeword_models=[onnx_wakeword_path], inference_framework='onnx')

    # Pre-wakeword buffer (stores int16 numpy arrays)
    pre_buffer_chunks = int(pre_buffer_duration_s * SAMPLE_RATE / BLOCKSIZE)
    audio_deque = deque(maxlen=pre_buffer_chunks)

    # Ensure queue is empty and flag is set before starting
    while not _thread_to_async_audio_queue.empty():
        try: _thread_to_async_audio_queue.get_nowait()
        except queue.Empty: break
    _client_is_listening.set() # Signal the callback to start putting audio in the queue

    # Variables for Connection/Streaming
    websocket = None
    stream_thread = None
    sender_task = None
    final_result = Exception("Listener did not complete.") # Default to error
    final_time = 0

    loop = asyncio.get_running_loop()

    # Audio Stream Thread
    def start_sd_stream():
        # This function runs in a separate thread
        global _client_is_listening, _thread_to_async_audio_queue
        stream_error = None
        print("[StreamThread] Started.")
        stream = None # Define stream here to ensure it's accessible in finally
        try:
            print(f"[StreamThread] Initializing InputStream (Blocksize: {BLOCKSIZE}, Format: int16)...")
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCKSIZE,
                device=None, # Default device
                channels=1,
                dtype='int16', # <--- Capture as int16 for OWW
                callback=_audio_callback
            )
            print("[StreamThread] InputStream initialized.")
            with stream:
                print("[StreamThread] Stream active (int16). Waiting for listening flag...")
                while _client_is_listening.is_set():
                    time.sleep(0.1) # Keep thread alive while flag is set
            print("[StreamThread] Exited 'with stream:' block (stream stopped/closed).")
        except Exception as exception:
            print(f"[StreamThread] Unexpected Error: {exception}")
            stream_error = exception
        finally:
            print("[StreamThread] Cleaning up stream thread...")
            if _client_is_listening and _client_is_listening.is_set():
                 _client_is_listening.clear()
            print(f"[StreamThread] Finished {'WITH' if stream_error else 'WITHOUT'} error.")

    stream_thread = threading.Thread(target=start_sd_stream, daemon=True)
    stream_thread.start()
    print("[MainAsync] Audio stream thread started.")

    try:
        # Stage 1: Local Wakeword Detection (using int16)
        print(f"\nListening locally for wakeword '{oww_activation_keyword}' (using int16 audio)...")
        while current_state == STATE_WAITING_FOR_KEYWORD:
            try:
                # Get int16 audio chunk from the thread-safe queue
                audio_chunk_int16 = await loop.run_in_executor(None, _thread_to_async_audio_queue.get, True, 0.1)

                # Add int16 chunk to pre-buffer
                audio_deque.append(audio_chunk_int16)

                # Feed int16 chunk directly to OWW (flatten if needed, depends on OWW version/model)
                # InputStream gives (BLOCKSIZE, 1), OWW usually wants (N,)
                prediction = oww_model.predict(audio_chunk_int16.flatten())

                score = prediction.get(oww_activation_keyword)
                print(f"\rOWW Score ({oww_activation_keyword}): {score:.2f} ", end="")

                if score > oww_threshold:
                    print(f"\n*** Activation keyword '{oww_activation_keyword}' detected! ***")
                    print("Connecting to server for command processing...")
                    current_state = STATE_SENDING_COMMAND
                    oww_model.reset() # Reset OWW state

            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            except Exception as e:
                print(f"\nError during local wakeword detection: {e}", file=sys.stderr)
                raise

        # Stage 2: Connect to Server and Stream Command (sending float32)
        if current_state == STATE_SENDING_COMMAND:
            print(f"Attempting to connect to server: {uri}")
            websocket = await asyncio.wait_for(
                websockets.connect(uri, max_size=2 * 1024 * 1024),
                timeout=5.0
            )
            print(f"Connected successfully.")

            # 1. Send Configuration for Command Processing
            config_message = {
                "operation": "start_command_transcription",
                "termination_keyword": termination_keyword,
                "command_end_silence_s": command_end_silence_s,
                # *** Specify float32 here, as that's what we send ***
                "audio_params": {"sample_rate": SAMPLE_RATE, "dtype": "float32", "channels": 1},
                "stt_model": stt_model,
                "vad_threshold": vad_threshold,
                "min_silence_ms": min_silence_ms,
                "buffer_size_s": buffer_size_s,
            }
            await websocket.send(json.dumps(config_message))
            print("Sent command transcription configuration (expecting server to handle float32).")

            # 2. Wait for Server Acknowledgment
            response_str = await asyncio.wait_for(websocket.recv(), timeout=10.0)
            response = json.loads(response_str)
            if response.get("status") != "listening_for_command":
                error_msg = f"Server did not acknowledge command listening: {response.get('message', 'Unknown error')}"
                raise ConnectionAbortedError(error_msg)
            print("Server acknowledged, ready for command audio.")

            # 3. Send Pre-Wakeword Buffer (Convert int16 -> float32)
            print(f"Sending {len(audio_deque)} chunks from pre-buffer (converting to float32)...")
            for chunk_int16 in audio_deque:
                # Convert int16 numpy array to float32 numpy array and normalize
                chunk_float32 = chunk_int16.astype(np.float32) / 32768.0
                # Send the bytes of the float32 array
                await websocket.send(chunk_float32.tobytes())
            audio_deque.clear() # Clear deque, it's sent

            # 4. Audio Sender Task (for live audio, convert int16 -> float32)
            async def audio_sender():
                print("Live audio sender task started (converting int16 -> float32).")
                while current_state == STATE_SENDING_COMMAND and _client_is_listening.is_set():
                    try:
                        # Get int16 audio chunk
                        audio_chunk_int16 = await loop.run_in_executor(None, _thread_to_async_audio_queue.get, True, 0.1)
                        if audio_chunk_int16 is not None:
                            # Convert int16 -> float32 and normalize
                            audio_chunk_float32 = audio_chunk_int16.astype(np.float32) / 32768.0
                            # Send float32 bytes
                            await websocket.send(audio_chunk_float32.tobytes())
                    except queue.Empty:
                        await asyncio.sleep(0.01)
                    except websockets.exceptions.ConnectionClosed:
                        print("Sender: Connection closed by server.")
                        break
                    except asyncio.CancelledError:
                        print("Sender: Task cancelled.")
                        break
                    except Exception as exception:
                        print(f"Error in audio sender: {type(exception).__name__} {exception}")
                        break
                print("Audio sender task finished.")

            sender_task = asyncio.create_task(audio_sender())

            # 5. Wait ONLY for Final Result from Server
            print("[MainAsync] Waiting for final result from server...")
            receiver_task = asyncio.create_task(websocket.recv())

            try:
                done, pending = await asyncio.wait(
                    [receiver_task, sender_task],
                    return_when=asyncio.FIRST_COMPLETED
                )

                if receiver_task in done:
                    final_response_str = receiver_task.result()
                    final_response = json.loads(final_response_str)
                    print(f"[MainAsync] Received final response from server: {final_response}")

                    if final_response.get("status") == "result":
                        final_result = final_response.get("command")
                        final_time = final_response.get("time")
                    elif final_response.get("status") == "terminated":
                        print("Server indicated termination.")
                        final_result = None
                    elif final_response.get("status") == "error":
                        error_msg = final_response.get('message', 'Unknown server error')
                        final_result = ConnectionAbortedError(f"Server Error: {error_msg}")
                    else:
                        final_result = ConnectionAbortedError(f"Unknown server status: {final_response.get('status')}")

                elif sender_task in done:
                    sender_exception = sender_task.exception()
                    if sender_exception:
                         print(f"[MainAsync] Sender task failed: {sender_exception}")
                         final_result = sender_exception
                    else:
                         print("[MainAsync] Sender task completed unexpectedly (connection likely closed).")
                         if isinstance(final_result, Exception) and str(final_result) == "Listener did not complete.":
                             final_result = ConnectionAbortedError("Connection closed before result received.")

                for task in pending:
                    task.cancel()
                    try: await task
                    except asyncio.CancelledError: pass
                    except Exception as e: print(f"[MainAsync] Error cancelling pending task: {e}")

            except websockets.exceptions.ConnectionClosed as e:
                 print(f"[MainAsync] Connection closed while waiting: Code={e.code}, Reason='{e.reason}'")
                 if isinstance(final_result, Exception) and str(final_result) == "Listener did not complete.":
                      final_result = None if e.code in (1000, 1001) else ConnectionAbortedError(f"Connection closed: {e.code}")
            except asyncio.CancelledError:
                print("[MainAsync] Main task cancelled.")
                if isinstance(final_result, Exception) and str(final_result) == "Listener did not complete.":
                     final_result = Exception("Listener task was cancelled.")
            except Exception as e_recv:
                print(f"[MainAsync] Exception during receive/wait: {type(e_recv).__name__}: {e_recv}")
                if isinstance(final_result, Exception) and str(final_result) == "Listener did not complete.":
                    final_result = e_recv

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt detected. Stopping listener...")
        final_result = "KeyboardInterrupt"
    except websockets.exceptions.WebSocketException as e:
         print(f"\nWebSocket connection error: {e}", file=sys.stderr)
         final_result = e
    except ConnectionRefusedError as e:
        print(f"\nConnection refused. Is the server running at {uri}? Details: {e}", file=sys.stderr)
        final_result = e
    except asyncio.TimeoutError as e:
        print(f"\nOperation timed out: {e}", file=sys.stderr)
        final_result = e
    except Exception as e:
        import traceback
        print(f"\n--- An unexpected error occurred in main listener: {e} ---", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        final_result = e
    finally:
        # --- Cleanup --- (Identical to previous version)
        print("\n[MainAsync] Cleaning up client listener...")
        _client_is_listening.clear() # Signal audio callback thread to stop

        # Stop sender task first
        if sender_task and not sender_task.done():
            print("[MainAsync] Cancelling sender task...")
            sender_task.cancel()
            try:
                await asyncio.wait_for(sender_task, timeout=1.0)
            except asyncio.TimeoutError: print("Sender task cancel timed out.")
            except asyncio.CancelledError: print("Sender task cancelled.")
            except Exception as e: print(f"Error awaiting cancelled sender: {e}")

        # Wait for audio stream thread
        if stream_thread and stream_thread.is_alive():
            print("[MainAsync] Waiting for audio stream thread to join...")
            stream_thread.join(timeout=2.0)
            if stream_thread.is_alive():
                 print("[MainAsync] Warning: Audio stream thread did not join cleanly.")

        # Close websocket
        if websocket:
            print("[MainAsync] Closing websocket connection...")
            try:
                await websocket.close(code=1000, reason="Client cleanup")
            except Exception as e_close:
                print(f"Error closing websocket: {e_close}")

        # Clear the thread-safe queue again
        while not _thread_to_async_audio_queue.empty():
            try: _thread_to_async_audio_queue.get_nowait()
            except queue.Empty: break

        print("[MainAsync] Client listener cleanup finished.")

        # Return result
        if isinstance(final_result, Exception):
            return final_result
        else:
            return final_result, final_time # Return command/None and time