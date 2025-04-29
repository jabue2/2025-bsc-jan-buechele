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
OWW_EXPECTED_CHUNK_SIZE = 1280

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
        oww_model: WakewordModel,
        oww_term_model: WakewordModel,
        whisper_model: WhisperModel,
        oww_activation_keyword: str,
        oww_threshold: float,
        termination_keyword: str,
        command_end_silence_s: float,
        vad_params: dict,
        is_running_flag: list,
        current_state: list,
        grace_period: bool,
        grace_period_s: float
):
    global audio_queue, result_queue
    print("Processing worker started.")
    # This buffer now only stores audio after the wakeword for Whisper
    whisper_buffer = np.array([], dtype=np.int16)
    command_text_buffer = ""
    last_speech_time_in_buffer = 0.0
    last_chunk_ts = chunk_ts = 0
    grace_period_end = time.time() + grace_period_s

    termination_command_lower = termination_keyword.lower().strip().replace('.', '').replace(',', '')

    while is_running_flag[0]:
        try:
            if grace_period_end > time.time() and grace_period:
                current_state[0] = STATE_CAPTURING_COMMAND
            elif grace_period_end < time.time() and grace_period:
                current_state[0] = STATE_WAITING_FOR_KEYWORD
                grace_period = False
                print(f"Grace period ended, listening for keyword '{oww_activation_keyword}'...")
            # Get audio chunk
            try:
                # Wait briefly for audio
                timeout = 0.1  # Shorter timeout, suitable for OWW checking
                audio_chunk, chunk_ts = audio_queue.get(block=True, timeout=timeout)
            except queue.Empty:
                # If capturing command, and queue is empty, we might need to check for silence
                if current_state[0] == STATE_CAPTURING_COMMAND and len(whisper_buffer) > SAMPLE_RATE * 0.3:
                    audio_chunk = None  # Signal no new audio, just process buffer
                else:
                    continue  # Otherwise, just loop back and wait for more audio

            # State: Waiting for Keyword
            if current_state[0] == STATE_WAITING_FOR_KEYWORD:
                if audio_chunk is not None:
                    prediction_activation = oww_model.predict(audio_chunk)
                    prediction_termination = oww_term_model.predict(audio_chunk)
                    score_activation = prediction_activation.get(oww_activation_keyword)
                    score_termination = prediction_termination.get(termination_keyword)
                    print(
                        f"\rOWW Score ({oww_activation_keyword}): {score_activation:.2f}, OWW Score ({termination_keyword}): {score_termination:.2f} ",
                        end="")
                    if score_activation > oww_threshold:
                        print(f"\n*** Activation keyword '{oww_activation_keyword}' detected! ***")
                        current_state[0] = STATE_CAPTURING_COMMAND
                        oww_model.reset()
                        print("Listening for command...")
                        # Clear buffers for the command
                        whisper_buffer = np.array([], dtype=np.int16)
                        command_text_buffer = ""
                        last_speech_time_in_buffer = 0.0
                    elif score_termination > oww_threshold:
                        print(f"\n*** Termination keyword '{termination_keyword}' detected! ***")
                        result_queue.put_nowait(("TERMINATED", time.time()))
                        is_running_flag[0] = False
                        break


            # State: Capturing Command
            elif current_state[0] == STATE_CAPTURING_COMMAND:
                if audio_chunk is not None:
                    whisper_buffer = np.concatenate((whisper_buffer, audio_chunk))
                    last_chunk_ts = chunk_ts

                # Decide whether to transcribe (enough audio OR timeout suggests silence)
                should_transcribe = False
                # Need a minimum amount to transcribe effectively
                min_transcribe_len = int(SAMPLE_RATE * 0.5)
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
                    processing_end = time.time()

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
                        last_speech_time_in_buffer = segment.end

                    if not is_running_flag[0]: break  # Exit outer loop if terminated

                    # Append transcribed text to the overall command buffer
                    if current_segment_texts:
                        command_text_buffer += current_segment_texts
                        # Remove potential double spaces
                        command_text_buffer = " ".join(command_text_buffer.split())
                        print(f"  Current Command: \"{command_text_buffer}\"")

                    # Check for End of Command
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
                        is_running_flag[0] = False
                        break

                    else:
                        # Not enough silence or no text captured yet, continue
                        print(
                            f"  Continuing capture (Silence: {silence_duration_at_end:.2f}s < {command_end_silence_s}s)")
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
        onnx_wakeword_path: str,
        onnx_term_model_path: str,
        oww_activation_keyword: str,
        whisper_model_name: str,
        termination_keyword: str,
        grace_period: bool,
        grace_period_s: float = 25,
        command_end_silence_s: float = 1.5,
        device_id=None,
        compute_type: str = "int8",
        device_type: str = "cpu",
        vad_threshold: float = 0.5,
        min_silence_ms: int = 100,
        oww_threshold: float = 0.5,
        blocksize: int = OWW_EXPECTED_CHUNK_SIZE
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
        # Load Models
        print(f"Loading OWW model: {onnx_wakeword_path} (Keyword: '{oww_activation_keyword}')")
        print(f"Loading OWW model: {onnx_term_model_path} (Keyword: '{termination_keyword}')")
        oww_model = WakewordModel(wakeword_models=[onnx_wakeword_path], inference_framework='onnx', vad_threshold=0.5)
        oww_term_model = WakewordModel(wakeword_models=[onnx_term_model_path], inference_framework='onnx',
                                       vad_threshold=0.5)
        print(f"Loading Whisper model '{whisper_model_name}' ({device_type}/{compute_type})...")
        whisper_model = WhisperModel(whisper_model_name, device=device_type, compute_type=compute_type)
        print("Models loaded.")

        vad_params = dict(threshold=vad_threshold, min_silence_duration_ms=min_silence_ms)

        if not grace_period:
            print(f"Listening for activation: '{oww_activation_keyword}' (OWW Threshold: {oww_threshold})")
            print(f"Listening for termination: '{termination_keyword}' (OWW Threshold: {oww_threshold})")
        else:
            print(f"Grace Period started, no keyword needed for: '{grace_period_s}' seconds.")

        # Start Worker Thread-
        transcription_thread = threading.Thread(
            target=transcribe_worker,
            args=(
                oww_model, oww_term_model, whisper_model, oww_activation_keyword, oww_threshold,
                termination_keyword, command_end_silence_s, vad_params,
                is_running_flag, current_state, grace_period, grace_period_s
            ),
            daemon=True
        )
        transcription_thread.start()

        # Start Audio Stream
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

        # Wait for Result
        final_result_data = result_queue.get(block=True)

        # Handle Result
        if isinstance(final_result_data, Exception):
            print(f"Worker thread error: {final_result_data}")
            return final_result_data
        elif isinstance(final_result_data, tuple) and len(final_result_data) == 2:
            result_code, latency = final_result_data
            if result_code == "TERMINATED":
                print("Termination keyword detected.")
                return None
            else:
                print("Command captured.")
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
        # Cleanup
        print("Cleaning up resources...")
        if stream is not None:
            if stream.active: stream.stop()
            stream.close()
        is_running_flag[0] = False
        if transcription_thread is not None and transcription_thread.is_alive():
            print("Waiting for worker thread...")
            transcription_thread.join(timeout=1.0)
        while not audio_queue.empty(): audio_queue.get_nowait()
        while not result_queue.empty(): result_queue.get_nowait()
        print("Listener finished.")
