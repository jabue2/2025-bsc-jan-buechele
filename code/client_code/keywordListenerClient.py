import asyncio
import json
import queue
import sys

import sounddevice as sd
import websockets
import threading
import traceback
import time

# Client Config
SAMPLE_RATE = 16000
BLOCK_DURATION_MS = 100  # Send 100ms chunks
BLOCKSIZE = int(SAMPLE_RATE * BLOCK_DURATION_MS / 1000)

# Queue & Event for Audio Handling
_client_audio_queue = queue.Queue()
_client_is_listening = threading.Event()


# Puts audio chunks into the thread-safe queue.
def _client_audio_callback(indata, status):
    if status:
        print(status, file=sys.stderr)
    if _client_is_listening.is_set():
        try:
            # Send raw bytes directly
            _client_audio_queue.put_nowait(indata.tobytes())
        except queue.Full:
            pass  # Ignore if queue is full


# Connects to server, streams audio, waits for keyword/command result.
async def remote_listen_for_keyword(uri, activation_keyword, termination_keyword, command_end_silence_s, stt_model,
                                    vad_threshold, min_silence_ms, buffer_size_s):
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
        print(f"Attempting to connect to server: {uri}")
        websocket = await asyncio.wait_for(
            websockets.connect(uri, max_size=1 * 1024 * 1024),
            timeout=5.0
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
        # config_message = {k: v for k, v in config_message.items() if v is not None}  # Clean Nones
        await websocket.send(json.dumps(config_message))
        print("Sent listener configuration.")

        # 2. Wait for Server Acknowledgment
        response_str = await asyncio.wait_for(websocket.recv(), timeout=5.0)
        response = json.loads(response_str)
        if response.get("status") != "listening":
            error_msg = f"Server did not acknowledge: {response.get('message', 'Unknown error')}"
            raise ConnectionAbortedError(error_msg)

        print("Server acknowledged listening.")

        # Setup Audio Streaming
        loop = asyncio.get_running_loop()

        # 3. Audio Sender Task
        async def audio_sender():
            print("Audio sender task started.")
            while _client_is_listening.is_set():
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
                except Exception as exception:
                    print(f"Error in audio sender: {exception}")
                    _client_is_listening.clear()
                    break
            print("Audio sender task finished.")

        # Start Audio Sender Task
        sender_task = asyncio.create_task(audio_sender())

        # Stream Starting Function
        def start_sd_stream():
            global _client_is_listening, _client_audio_queue
            stream_error = None  # Local error reporting

            print("[StreamThread] Started.")
            try:
                # Stream Initialization
                print(f"[StreamThread] Initializing InputStream...")
                stream = sd.InputStream(
                    samplerate=SAMPLE_RATE, blocksize=BLOCKSIZE, device=None,
                    channels=1, dtype='float32', callback=_client_audio_callback
                )
                print("[StreamThread] InputStream initialized.")

                with stream:
                    print("[StreamThread] Stream active via 'with'. Entering keep-alive loop.")
                    while _client_is_listening.is_set():
                        time.sleep(0.1)
                    # The loop exits only when _client_is_listening.clear() is called elsewhere
                    print("[StreamThread] Exited keep-alive loop (_client_is_listening was cleared).")
                print("[StreamThread] Exited 'with stream:' block (stream stopped/closed).")

            except Exception as exception:
                print(f"[StreamThread] Unexpected Error: {exception}")
                print(traceback.format_exc())
                stream_error = exception
                if _client_is_listening and _client_is_listening.is_set(): _client_is_listening.clear()
            finally:
                print("[StreamThread] Entering/Exiting finally block.")
                if stream_error:
                    print(f"[StreamThread] Finished WITH error: {stream_error}")
                else:
                    print("[StreamThread] Finished WITHOUT error.")

        stream_thread = threading.Thread(target=start_sd_stream, daemon=True)
        stream_thread.start()

        # 5. Wait ONLY for Final Result from Server
        print("[MainAsync] Waiting for final result from server...")
        receiver_task = asyncio.create_task(websocket.recv())

        try:
            final_response_str = await receiver_task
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
            print(f"[MainAsync] ConnectionClosed caught while awaiting recv: {e.rcvd.code}")
            final_result = None if e.rcvd.code in (1000, 1001) else ConnectionAbortedError(
                f"Connection closed: {e.rcvd.code}")

        except asyncio.CancelledError:
            print("[MainAsync] Receiver task was cancelled externally.")
            # Ensure final_result reflects this if not already set
            if isinstance(final_result, type) and issubclass(final_result, Exception):
                final_result = Exception("Listener task was cancelled.")

        except Exception as e_recv:
            # Catch other errors during recv/processing
            print(f"[MainAsync] Exception caught during/after recv: {type(e_recv).__name__}: {e_recv}")
            if isinstance(final_result, type) and issubclass(final_result, Exception):
                final_result = e_recv

    except Exception as e:
        print(f"[MainAsync] An unexpected error occurred in outer block: {e}")
        if isinstance(final_result, type) and issubclass(final_result, Exception): final_result = e

    finally:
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
            except Exception as e:
                print(f"Error during final sender task cleanup: {e}")

        # Wait for stream thread
        if stream_thread and stream_thread.is_alive():
            print("[MainAsync] Waiting for audio stream thread...")
            stream_thread.join(timeout=2.0)

        # Close websocket
        if websocket:
            print("[MainAsync] Closing websocket connection...")
            try:
                await websocket.close(code=1000, reason="Client cleanup")
            except Exception as e_close:
                print(f"Error closing websocket: {e_close}")

        print("[MainAsync] Client listener cleanup finished.")

        return final_result
