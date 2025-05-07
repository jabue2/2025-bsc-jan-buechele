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

def audio_callback(indata, frames, times, status):
    """Called in the audio thread for each block."""
    global audio_queue
    if status:
        print(status, file=sys.stderr)
    mono_data = indata.flatten()
    try:
        arrival_ts = time.time()
        audio_queue.put_nowait((mono_data, arrival_ts))
    except queue.Full:
        pass

def transcribe_worker(
    oww_model: WakewordModel,
    oww_term_model: WakewordModel,
    whisper_model_interim: WhisperModel,
    whisper_model_final: WhisperModel,
    oww_activation_keyword: str,
    oww_threshold: float,
    termination_keyword: str,
    command_end_silence_s: float,
    vad_params: dict,
    is_running_flag: list,
    current_state: list,
    interim_chunk_s: float = 0.25
):
    global audio_queue, result_queue
    print("Processing worker started.")

    # Buffers for interim & full command
    audio_buffer = np.array([], dtype=np.float32)
    full_command_audio_buffer = np.array([], dtype=np.float32)

    command_text_buffer = ""
    speech_has_started = False
    last_speech_time = None
    last_chunk_ts = None

    # Interim chunk size (in frames)
    interim_whisper_chunk_frames = int(interim_chunk_s * SAMPLE_RATE)
    min_process_frames = int(0.5 * SAMPLE_RATE)
    if interim_whisper_chunk_frames < min_process_frames:
        interim_whisper_chunk_frames = min_process_frames

    while is_running_flag[0]:
        try:
            # Try to get an audio block (or time out → signal silence)
            try:
                audio_chunk, chunk_ts = audio_queue.get(block=True, timeout=0.1)
                last_chunk_ts = chunk_ts
                frame = audio_chunk.astype(np.float32) / 32768.0
            except queue.Empty:
                audio_chunk = None
                frame = None

            # --- WAITING FOR ACTIVATION KEYWORD ---
            if current_state[0] == STATE_WAITING_FOR_KEYWORD:
                if audio_chunk is not None:
                    score_act = oww_model.predict(audio_chunk).get(oww_activation_keyword, 0.0)
                    score_term = oww_term_model.predict(audio_chunk).get(termination_keyword, 0.0)
                    print(f"\rOWW '{oww_activation_keyword}': {score_act:.2f}, '{termination_keyword}': {score_term:.2f}", end="")
                    if score_act > oww_threshold:
                        print(f"\n*** Activation '{oww_activation_keyword}' detected! ***")
                        current_state[0] = STATE_CAPTURING_COMMAND
                        oww_model.reset()
                        print("Listening for command…")
                        audio_buffer = np.array([], dtype=np.float32)
                        full_command_audio_buffer = np.array([], dtype=np.float32)
                        command_text_buffer = ""
                        speech_has_started = False
                        last_speech_time = None
                    elif score_term > oww_threshold:
                        print(f"\n*** Termination '{termination_keyword}' detected! ***")
                        result_queue.put_nowait(("TERMINATED", time.time()))
                        is_running_flag[0] = False
                        break

            # --- CAPTURING COMMAND AUDIO & INTERIM TRANSCRIPTS ---
            elif current_state[0] == STATE_CAPTURING_COMMAND:
                if frame is not None:
                    audio_buffer = np.concatenate((audio_buffer, frame))
                    full_command_audio_buffer = np.concatenate((full_command_audio_buffer, frame))

                if len(audio_buffer) >= interim_whisper_chunk_frames:
                    # Interim pass with small model
                    t0 = time.time()
                    segments, info = whisper_model_interim.transcribe(
                        audio_buffer,
                        beam_size=3,
                        vad_filter=True,
                        vad_parameters=vad_params
                    )
                    t1 = time.time()

                    speech_in_pass = False
                    pass_texts = []
                    last_speech_in_pass = 0.0
                    for seg in segments:
                        txt = seg.text.strip()
                        if not txt:
                            continue
                        speech_in_pass = True
                        pass_texts.append(txt)
                        last_speech_in_pass = seg.end

                    if pass_texts:
                        if not speech_has_started:
                            speech_has_started = True
                        last_speech_time = time.time()
                        chunk_txt = " ".join(pass_texts)
                        command_text_buffer = " ".join((command_text_buffer + " " + chunk_txt).split())
                        print(f"\nInterim → \"{command_text_buffer}\"")

                    # End-of-command by silence?
                    if speech_has_started and last_speech_time is not None:
                        silence = time.time() - last_speech_time
                        if silence >= command_end_silence_s:
                            # FINAL pass with full-quality model
                            print(f"\n— Silence {silence:.2f}s ≥ {command_end_silence_s}s → FINAL transcription —")
                            tf0 = time.time()
                            final_segs, final_info = whisper_model_final.transcribe(
                                full_command_audio_buffer,
                                beam_size=5,
                                vad_filter=True,
                                vad_parameters={'min_silence_duration_ms': 250}
                            )
                            tf1 = time.time()

                            final_parts = [s.text.strip() for s in final_segs if s.text.strip()]
                            final_command = " ".join(final_parts).strip()
                            print(f"\nFinal Command: \"{final_command}\"")

                            stt_cpu = tf1 - tf0
                            stt_wall = tf1 - (last_chunk_ts or tf0)
                            total_latency = silence + stt_cpu + stt_wall
                            result_queue.put_nowait((final_command, total_latency))
                            is_running_flag[0] = False
                            break

                    # Trim interim buffer
                    audio_buffer = audio_buffer[interim_whisper_chunk_frames:]
                    max_buf = interim_whisper_chunk_frames * 2
                    if len(audio_buffer) > max_buf:
                        audio_buffer = audio_buffer[-max_buf:]

        except Exception as e:
            print(f"\nError in processing worker: {e}", file=sys.stderr)
            is_running_flag[0] = False
            try:
                result_queue.put_nowait(Exception(f"Worker error: {e}"))
            except queue.Full:
                pass
            break

    print("Processing worker finished.")


def listen_for_keyword_oww(
    onnx_wakeword_path: str,
    onnx_term_model_path: str,
    oww_activation_keyword: str,
    whisper_model_name: str,
    termination_keyword: str,
    command_end_silence_s: float,
    device_id=None,
    compute_type: str = "int8",
    device_type: str = "cpu",
    vad_threshold: float = 0.5,
    min_silence_ms: int = 250,
    oww_threshold: float = 0.5,
    blocksize: int = OWW_EXPECTED_CHUNK_SIZE
):
    global audio_queue, result_queue
    # Clear queues
    while not audio_queue.empty():
        audio_queue.get_nowait()
    while not result_queue.empty():
        result_queue.get_nowait()

    is_running_flag = [True]
    current_state = [STATE_WAITING_FOR_KEYWORD]
    stream = None
    transcription_thread = None

    try:
        # Load OWW models
        print(f"Loading OWW activation model: {onnx_wakeword_path} → '{oww_activation_keyword}'")
        oww_model = WakewordModel(
            wakeword_models=[onnx_wakeword_path],
            inference_framework='onnx',
            vad_threshold=0.5
        )
        print(f"Loading OWW termination model: {onnx_term_model_path} → '{termination_keyword}'")
        oww_term_model = WakewordModel(
            wakeword_models=[onnx_term_model_path],
            inference_framework='onnx',
            vad_threshold=0.5
        )

        # Load Whisper interim & final
        print("Loading interim Whisper model 'tiny.en' (fast, low-accuracy)…")
        whisper_model_interim = WhisperModel(
            "tiny.en", device=device_type, compute_type=compute_type
        )
        print(f"Loading final Whisper model '{whisper_model_name}' (full quality)…")
        whisper_model_final = WhisperModel(
            whisper_model_name, device=device_type, compute_type=compute_type
        )

        print("Models loaded.")

        vad_params = {'threshold': vad_threshold, 'min_silence_duration_ms': min_silence_ms}

        # Start the transcription thread
        transcription_thread = threading.Thread(
            target=transcribe_worker,
            args=(
                oww_model, oww_term_model,
                whisper_model_interim, whisper_model_final,
                oww_activation_keyword, oww_threshold,
                termination_keyword, command_end_silence_s,
                vad_params, is_running_flag, current_state
            ),
            daemon=True
        )
        transcription_thread.start()

        # Open audio stream
        print(f"Opening audio stream (device={device_id or 'default'}, blocksize={blocksize})…")
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=blocksize,
            device=device_id,
            channels=1,
            dtype='int16',
            callback=audio_callback
        )
        stream.start()
        print("\nStream active. Listening… (Ctrl+C to stop)")

        # Wait for final result
        result = result_queue.get(block=True)
        if isinstance(result, Exception):
            raise result

        code, latency = result
        if code == "TERMINATED":
            print("Termination keyword triggered. Exiting.")
            return None
        else:
            print("✔ Command captured.")
            return code, latency

    except KeyboardInterrupt:
        print("\nStopped by user (KeyboardInterrupt).")
        is_running_flag[0] = False
        try:
            result_queue.put_nowait("KeyboardInterrupt")
        except queue.Full:
            pass
        return "KeyboardInterrupt"

    finally:
        print("Cleaning up…")
        if stream is not None:
            stream.stop()
            stream.close()
        is_running_flag[0] = False
        if transcription_thread and transcription_thread.is_alive():
            transcription_thread.join(timeout=1.0)
        while not audio_queue.empty():
            audio_queue.get_nowait()
        while not result_queue.empty():
            result_queue.get_nowait()
        print("Listener finished.")
