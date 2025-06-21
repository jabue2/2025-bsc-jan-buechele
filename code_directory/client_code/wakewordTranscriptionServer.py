import asyncio
import json
import queue
import sys
import sounddevice as sd
import websockets
import threading
import time
import numpy as np
from collections import deque
from openwakeword.model import Model as WakewordModel

import code_directory.config as config

# Configuration
SAMPLE_RATE = config.SAMPLE_RATE
OWW_EXPECTED_CHUNK_SIZE = config.OWW_CHUNK_SIZE
BLOCKSIZE = OWW_EXPECTED_CHUNK_SIZE

# Audio Handling
_thread_to_async_audio_queue = queue.Queue(maxsize=100)
_client_is_listening = threading.Event()


# This runs in a separate thread
def _audio_callback(indata, frames, time, status):
    """
    Handles real-time audio data from an input device.
    As an audio callback, it captures and queues active audio frames for processing,
    discarding data on queue overflow.

    :param indata: The input audio data in the form of a NumPy array.
    :param frames: The number of audio frames captured during the callback period.
    :param time: The current timing information of the callback.
    :param status: Indicates the state of the audio stream.
    :return: None
    """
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
        uri: str,
        onnx_wakeword_path: str,
        onnx_term_model_path: str,
        oww_activation_keyword: str,
        oww_threshold: float,
        pre_buffer_duration_s: float,
        termination_keyword: str,
        command_end_silence_s: float,
        stt_model: str,
        device_id: int
):
    """
    Listens for local activation and termination keywords using specified wakeword models.
    Upon activation, connects to a remote server, streams pre-buffered and live audio for command transcription,
    and processes the command on the server.

    :param uri: Remote transcription server URI.
    :param onnx_wakeword_path: Path to ONNX wakeword model for activation keyword.
    :param onnx_term_model_path: Path to ONNX model for termination keyword.
    :param oww_activation_keyword: Activation keyword.
    :param oww_threshold: Wakeword detection threshold.
    :param pre_buffer_duration_s: Pre-buffer duration (seconds) for audio sent upon activation.
    :param termination_keyword: Termination keyword.
    :param command_end_silence_s: Silence duration (seconds) to end command transcription.
    :param stt_model: STT model name/identifier for server transcription.
    :param device_id: Audio recording device ID.
    :return: Transcribed command string on success, else raises an exception.
    """
    global _client_is_listening, _thread_to_async_audio_queue

    # State Variables
    STATE_WAITING_FOR_KEYWORD = 0
    STATE_SENDING_COMMAND = 1
    STATE_TERMINATION_KEYWORD = 2
    current_state = STATE_WAITING_FOR_KEYWORD

    # Initialize Models and Buffers
    print(f"Loading OWW model: {onnx_wakeword_path} (Keyword: '{oww_activation_keyword}')")
    print(f"Loading OWW model: {onnx_term_model_path} (Keyword: '{termination_keyword}')")
    oww_model_activation = WakewordModel(wakeword_models=[onnx_wakeword_path], inference_framework='onnx')
    oww_model_termination = WakewordModel(wakeword_models=[onnx_term_model_path], inference_framework='onnx')

    # Pre-wakeword buffer (stores int16 numpy arrays)
    pre_buffer_chunks = int(pre_buffer_duration_s * SAMPLE_RATE / BLOCKSIZE)
    audio_deque = deque(maxlen=pre_buffer_chunks)

    # Ensure the queue is empty and the flag is set before starting
    while not _thread_to_async_audio_queue.empty():
        try:
            _thread_to_async_audio_queue.get_nowait()
        except queue.Empty:
            break
    _client_is_listening.set()  # Signal the callback to start putting audio in the queue

    # Variables for Connection/Streaming
    websocket = None
    sender_task = None
    final_result = Exception("Listener did not complete.")  # Default to error
    final_time = 0
    time_sent = 0
    baseline_stt = 0
    delta_stt = 0

    loop = asyncio.get_running_loop()

    # Audio Stream Thread
    def start_sd_stream():
        """
        Asynchronous function managing a voice control workflow.
        It initiates remote transcription, wakeword detection, and command termination using
        provided model configurations. The function processes streamed audio for wakeword and command detection,
        employing a stopping mechanism based on keyword or silence, utilizing pre-configured ONNX models
        and an optional speech-to-text model.
        """
        # This function runs in a separate thread
        global _client_is_listening, _thread_to_async_audio_queue
        stream_error = None
        print("[StreamThread] Started.")
        try:
            print(f"[StreamThread] Initializing InputStream (Blocksize: {BLOCKSIZE}, Format: int16)...")
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCKSIZE,
                device=device_id,
                channels=1,
                dtype='int16',
                callback=_audio_callback
            )
            print("[StreamThread] InputStream initialized.")
            with stream:
                print("[StreamThread] Stream active (int16). Waiting for listening flag...")
                while _client_is_listening.is_set():
                    time.sleep(0.1)  # Keep the thread alive while the flag is set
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
                prediction_activation = oww_model_activation.predict(audio_chunk_int16.flatten())
                prediction_termination = oww_model_termination.predict(audio_chunk_int16.flatten())
                score_activation = prediction_activation.get(oww_activation_keyword)
                score_termination = prediction_termination.get(termination_keyword)
                print(
                    f"\rOWW Score ({oww_activation_keyword}): {score_activation:.2f}, OWW Score ({termination_keyword}): {score_termination:.2f} ",
                    end="")
                if score_activation > oww_threshold:
                    print(f"\n*** Activation keyword '{oww_activation_keyword}' detected! ***")
                    print("Connecting to server for command processing...")
                    current_state = STATE_SENDING_COMMAND
                    oww_model_activation.reset()
                elif score_termination > oww_threshold:
                    print(f"\n*** Termination keyword '{termination_keyword}' detected! ***")
                    print("Stopping listener...")
                    current_state = STATE_TERMINATION_KEYWORD
                    oww_model_termination.reset()
                    break

            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            except Exception as e:
                print(f"\nError during local wakeword detection: {e}")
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
                "command_end_silence_s": command_end_silence_s,
                "audio_params": {"sample_rate": SAMPLE_RATE, "dtype": "float32", "channels": 1},
                "stt_model": stt_model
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
                chunk_float32 = chunk_int16.astype(np.float32) / 32768.0
                await websocket.send(chunk_float32.tobytes())
            audio_deque.clear()

            # 4. Audio Sender Task (for live audio, convert int16 -> float32)
            async def audio_sender():
                """
                Listens for a specific wakeword locally, then manages streaming audio input to a
                remote transcription system for speech command processing. This asynchronous function
                detects an activation keyword, streams audio for remote STT, and is flexibly configurable
                via various parameters.
                """
                print("Live audio sender task started (converting int16 -> float32).")
                while current_state == STATE_SENDING_COMMAND and _client_is_listening.is_set():
                    try:
                        audio_chunk = await loop.run_in_executor(None, _thread_to_async_audio_queue.get, True,
                                                                 0.1)
                        if audio_chunk is not None:
                            audio_chunk_float32 = audio_chunk.astype(np.float32) / 32768.0
                            await websocket.send(audio_chunk_float32.tobytes())
                    except queue.Empty:
                        await asyncio.sleep(0.01)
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
                        time_sent = final_response.get("time_sent")
                        baseline_stt = final_response.get("baseline_stt")
                        delta_stt = final_response.get("delta_stt")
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
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception as e:
                        print(f"[MainAsync] Error cancelling pending task: {e}")

            except Exception as e:
                print(f"[MainAsync] Exception detection: {type(e).__name__}: {e}")
                if isinstance(final_result, Exception) and str(final_result) == "Listener did not complete.":
                    final_result = e

        if current_state == STATE_TERMINATION_KEYWORD:
            print("Listener terminated.")
            final_result = "Listener terminated"

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt detected. Stopping listener...")
        final_result = "KeyboardInterrupt"
    except Exception as e:
        print(f"\n--- An unexpected error occurred in main listener: {e} ---")
        final_result = e
    finally:
        # Cleanup
        print("\n[MainAsync] Cleaning up client listener...")
        _client_is_listening.clear()  # Signal audio callback thread to stop

        # Stop the sender task first
        if sender_task and not sender_task.done():
            print("[MainAsync] Cancelling sender task...")
            sender_task.cancel()
            try:
                await asyncio.wait_for(sender_task, timeout=1.0)
            except Exception as e:
                print(f"Error awaiting cancelled sender: {e}")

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
            try:
                _thread_to_async_audio_queue.get_nowait()
            except queue.Empty:
                break

        print("[MainAsync] Client listener cleanup finished.")

        # Return result
        if isinstance(final_result, Exception):
            return final_result
        else:
            return final_result, final_time, time_sent, baseline_stt, delta_stt  # Return command/None and time
