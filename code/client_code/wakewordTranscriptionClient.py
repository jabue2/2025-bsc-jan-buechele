import queue
import sys
import sounddevice as sd
import numpy as np
import time
import threading
from openwakeword.model import Model as WakewordModel
from faster_whisper import WhisperModel

# States
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1

# Configuration & Globals
SAMPLE_RATE = 16000
# OWW often works well with 80ms chunks (1280 samples)
# The audio callback blocksize should ideally be a multiple or factor
# For simplicity, we let OWW handle internal buffering if chunks aren't exact size
OWW_EXPECTED_CHUNK_SIZE = 1280  # Informational, OWW handles slicing internally

audio_queue = queue.Queue()
result_queue = queue.Queue(maxsize=1)


# This is called (from a separate thread) for each audio block.
def audio_callback(indata, frames, times, status):
    global audio_queue
    if status:
        print(status, file=sys.stderr)
    mono_data = indata.flatten()
    try:
        arrival_ts = time.time()
        audio_queue.put_nowait((mono_data, arrival_ts))
    except queue.Full:
        pass


# Processes audio: OWW for activation, Whisper for command transcription/termination.
def transcribe_worker(
        oww_model: WakewordModel,  # <<< Added: OpenWakeword model instance
        whisper_model: WhisperModel,  # <<< Renamed: Whisper model instance
        oww_activation_keyword: str,  # <<< Added: The keyword label OWW listens for
        oww_threshold: float,  # <<< Added: Confidence threshold for OWW
        termination_keyword: str,
        command_end_silence_s: float,
        vad_params: dict,
        is_running_flag: list,
        current_state: list,
):
    global audio_queue, result_queue
    print("Processing worker started.")
    # This buffer now only stores audio after the wakeword for Whisper
    whisper_buffer = np.array([], dtype=np.int16)
    command_text_buffer = ""
    last_speech_time_in_buffer = 0.0
    last_command_finish_time = 0.0  # Track when command is finalized
    last_chunk_ts = chunk_ts = 0

    termination_command_lower = termination_keyword.lower().strip().replace('.', '').replace(',', '')

    while is_running_flag[0]:
        try:
            # Get audio chunk
            try:
                # Wait briefly for audio
                timeout = 0.1  # Shorter timeout, suitable for OWW checking
                audio_chunk, chunk_ts = audio_queue.get(block=True, timeout=timeout)
            except queue.Empty:
                # If capturing command, and queue is empty, we might need to check for silence
                if current_state[0] == STATE_CAPTURING_COMMAND and len(whisper_buffer) > SAMPLE_RATE * 0.3:
                    # Force transcription check to evaluate potential end-of-command silence
                    audio_chunk = None  # Signal no new audio, just process buffer
                else:
                    continue  # Otherwise, just loop back and wait for more audio

            # --- State: Waiting for Keyword ---
            if current_state[0] == STATE_WAITING_FOR_KEYWORD:
                if audio_chunk is not None:
                    # Feed chunk directly to openwakeword
                    prediction = oww_model.predict(audio_chunk)
                    score = prediction['hey_toy']
                    # Check if the specific keyword prediction is high enough
                    print(score)
                    if score > oww_threshold:
                        print(f"\n*** Activation keyword '{oww_activation_keyword}' detected! ***")
                        current_state[0] = STATE_CAPTURING_COMMAND
                        oww_model.reset()  # Reset OWW internal state
                        print("Listening for command...")
                        # Clear buffers for the command
                        whisper_buffer = np.array([], dtype=np.int16)
                        command_text_buffer = ""
                        last_speech_time_in_buffer = 0.0


            # --- State: Capturing Command ---
            elif current_state[0] == STATE_CAPTURING_COMMAND:
                # Add audio to the buffer meant for Whisper (if new audio arrived)
                if audio_chunk is not None:
                    whisper_buffer = np.concatenate((whisper_buffer, audio_chunk))
                    last_chunk_ts = chunk_ts

                # Decide whether to transcribe (enough audio OR timeout suggests silence)
                should_transcribe = False
                # Need a minimum amount to transcribe effectively
                min_transcribe_len = int(SAMPLE_RATE * 0.5)  # e.g. 0.5 seconds
                # Check if buffer is reasonably full OR if we timed out (audio_chunk is None)
                if len(whisper_buffer) >= min_transcribe_len and \
                        (len(whisper_buffer) >= int(
                            SAMPLE_RATE * 1.5) or audio_chunk is None):  # Transcribe if >1.5s or timed out
                    should_transcribe = True

                if should_transcribe:
                    processing_start_time = time.time()
                    # Transcribe the accumulated buffer
                    audio_for_whisper = whisper_buffer.astype(np.float32) / 32768.0
                    segments, info = whisper_model.transcribe(
                        audio_for_whisper,
                        beam_size=5,
                        vad_filter=True,
                        vad_parameters=vad_params
                    )
                    processing_start = processing_start_time
                    processing_end = time.time()  # same as processing_end_time

                    #  a) CPU time: how long Whisper took
                    stt_cpu_time = processing_end - processing_start

                    #  b) “user-stop → STT done”: gap between last sample arrival and end
                    if last_chunk_ts is not None:
                        stt_wall_latency = processing_end - last_chunk_ts
                    else:
                        stt_wall_latency = None
                    print(
                        f"Whisper processed {len(whisper_buffer) / SAMPLE_RATE:.2f}s in {processing_end - processing_start_time:.2f}s.")

                    speech_detected_in_this_pass = False
                    current_segment_texts = ""  # Collect text from this transcription pass

                    for segment in segments:
                        segment_text = segment.text.strip()
                        if not segment_text: continue

                        print(f"  Segment: \"{segment_text}\" [{segment.start:.2f}s -> {segment.end:.2f}s]")
                        current_segment_texts += segment_text + " "
                        speech_detected_in_this_pass = True
                        last_speech_time_in_buffer = segment.end  # Use VAD end time
                        segment_text_lower = segment_text.lower().replace(',', '').replace('.', '')

                        # Check ONLY for Termination Keyword
                        if termination_command_lower in segment_text_lower:
                            print(f"\nTermination keyword '{termination_keyword}' detected.")
                            result_queue.put_nowait(("TERMINATED", time.time()))  # Signal termination
                            is_running_flag[0] = False
                            break  # Exit segment loop

                    if not is_running_flag[0]: break  # Exit outer loop if terminated

                    # Append transcribed text to the overall command buffer
                    if current_segment_texts:
                        command_text_buffer += current_segment_texts
                        # Remove potential double spaces
                        command_text_buffer = " ".join(command_text_buffer.split())
                        print(f"  Current Command: \"{command_text_buffer}\"")

                    # Check for End of Command (Silence)
                    processed_duration_s = info.duration
                    silence_duration_at_end = processed_duration_s - last_speech_time_in_buffer if speech_detected_in_this_pass else processed_duration_s

                    # End command if silence detected AND we have actually captured some text
                    if command_text_buffer and silence_duration_at_end >= command_end_silence_s:
                        print("-" * 28)
                        print(f"End of command detected ({silence_duration_at_end:.2f}s silence).")
                        final_command = command_text_buffer.strip()
                        print(f"Final Command: \"{final_command}\"")
                        print("-" * 28)
                        stt_cpu_time = processing_end - processing_start_time
                        stt_wall_latency = processing_end - last_chunk_ts if last_chunk_ts is not None else None
                        total_latency = silence_duration_at_end + stt_cpu_time + stt_wall_latency
                        result_queue.put_nowait((final_command, total_latency))
                        is_running_flag[0] = False  # Stop after one command capture
                        break  # Exit outer loop

                    else:
                        # Not enough silence or no text captured yet, continue
                        print(
                            f"  Continuing capture (Silence: {silence_duration_at_end:.2f}s < {command_end_silence_s}s)")
                        # Clear buffer after processing to prevent it growing indefinitely
                        # VAD should handle reasonable continuity
                        whisper_buffer = np.array([], dtype=np.int16)
                        last_speech_time_in_buffer = 0.0


        except Exception as e:
            print(f"\nError in processing worker: {e}", file=sys.stderr)
            is_running_flag[0] = False
            try:
                result_queue.put_nowait(Exception(f"Worker error: {e}"))
            except queue.Full:
                pass
            break

    print("Processing worker finished.")


# Listens using OWW, captures command with Whisper.
def listen_for_keyword_oww(
        onnx_wakeword_path: str,  # <<< Added: Path to your .onnx model
        oww_activation_keyword: str,  # <<< Added: Keyword label in your model
        whisper_model_name: str,  # <<< Renamed parameter
        termination_keyword: str,
        command_end_silence_s: float = 1.5,
        device_id=None,
        compute_type: str = "default",
        device_type: str = "cpu",  # <<< Added default device type
        vad_threshold: float = 0.5,
        min_silence_ms: int = 100,
        oww_threshold: float = 0.2,  # <<< Added: OWW confidence threshold
        # Use a smaller blocksize for potentially faster OWW reaction
        blocksize: int = OWW_EXPECTED_CHUNK_SIZE  # e.g., 1280 samples (80ms)
):
    global audio_queue, result_queue
    # Ensure queues are empty at start
    while not audio_queue.empty(): audio_queue.get_nowait()
    while not result_queue.empty(): result_queue.get_nowait()

    is_running_flag = [True]
    current_state = [STATE_WAITING_FOR_KEYWORD]

    stream = None
    transcription_thread = None

    try:
        # --- Load Models ---
        print(f"Loading OWW model: {onnx_wakeword_path} (Keyword: '{oww_activation_keyword}')")
        try:
            oww_model = WakewordModel(wakeword_models=[onnx_wakeword_path], inference_framework='onnx',
                                      vad_threshold=0.5)
            print(device_id)
        except Exception as e:
            print(f"Error loading OWW model: {e}", file=sys.stderr)
            print("Please ensure the path is correct and the ONNX model is compatible.", file=sys.stderr)
            raise  # Re-raise the error to stop execution

        print(f"Loading Whisper model '{whisper_model_name}' ({device_type}/{compute_type})...")
        whisper_model = WhisperModel(whisper_model_name, device=device_type, compute_type=compute_type)
        print("Models loaded.")

        vad_params = dict(threshold=vad_threshold, min_silence_duration_ms=min_silence_ms)

        print(f"Listening for activation: '{oww_activation_keyword}' (OWW Threshold: {oww_threshold})")
        print(f"Listening for termination: '{termination_keyword}'")

        # --- Start Worker Thread ---
        transcription_thread = threading.Thread(
            target=transcribe_worker,
            args=(
                oww_model, whisper_model, oww_activation_keyword, oww_threshold,
                termination_keyword, command_end_silence_s, vad_params,
                is_running_flag, current_state
            ),
            daemon=True
        )
        transcription_thread.start()

        # --- Start Audio Stream ---
        print(
            f"Attempting audio stream (Device: {device_id if device_id is not None else 'Default'}, Blocksize: {blocksize})...")
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=blocksize,  # Use blocksize suitable for OWW if possible
            device=device_id,
            channels=1,
            dtype='int16',
            callback=audio_callback
        )
        stream.start()
        print("\nStream active. Listening... (Ctrl+C to stop)")

        # --- Wait for Result ---
        final_result_data = result_queue.get(block=True)

        # --- Handle Result ---
        if isinstance(final_result_data, Exception):
            print(f"Worker thread error: {final_result_data}", file=sys.stderr)
            return final_result_data
        elif isinstance(final_result_data, tuple) and len(final_result_data) == 2:
            result_code, latency = final_result_data
            if result_code == "TERMINATED":
                print("Termination keyword detected.")
                return None
            else:
                # Success case: command captured
                print("Command captured.")
                # Return command and duration since it was finalized
                return result_code, latency
        elif final_result_data == "KeyboardInterrupt":
            print("Stopping due to signal.")
            return "KeyboardInterrupt"
        else:
            print(f"Unknown result from worker: {final_result_data}", file=sys.stderr)
            return RuntimeError("Unknown result")


    except KeyboardInterrupt:
        print("\nStopping via KeyboardInterrupt...")
        is_running_flag[0] = False
        try:
            result_queue.put_nowait("KeyboardInterrupt")
        except queue.Full:
            pass
        return "KeyboardInterrupt"

    except Exception as e:
        print(f"\n--- Error in main listen function: {e} ---", file=sys.stderr)
        is_running_flag[0] = False
        try:
            result_queue.put_nowait(e)
        except queue.Full:
            pass
        return e

    finally:
        # --- Cleanup ---
        print("Cleaning up resources...")
        if stream is not None:
            if stream.active: stream.stop()
            stream.close()
        is_running_flag[0] = False
        if transcription_thread is not None and transcription_thread.is_alive():
            print("Waiting for worker thread...")
            transcription_thread.join(timeout=1.0)
        # Clear queues again just in case
        while not audio_queue.empty(): audio_queue.get_nowait()
        while not result_queue.empty(): result_queue.get_nowait()
        print("Listener finished.")
