import os
import queue
import sys
import psutil
import sounddevice as sd
import numpy as np
import time
import threading
from silero_vad import load_silero_vad, get_speech_timestamps
from openwakeword.model import Model as WakewordModel
from faster_whisper import WhisperModel
import code_directory.config as config

# States
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1

# Globals
SAMPLE_RATE = config.SAMPLE_RATE
OWW_CHUNK_SIZE = config.OWW_CHUNK_SIZE
FRAME_MS = config.FRAME_MS
FRAME_SIZE = config.FRAME_SIZE
BYTES_PER_SAMPLE = config.BYTES_PER_SAMPLE

BASELINE_RAM = 0

audio_queue = queue.Queue()
result_queue = queue.Queue(maxsize=1)

_STT_MODELS: dict[str, WhisperModel] = {}


def audio_callback(indata, frames, times, status):
    if status:
        print(status, file=sys.stderr)
    pcm16 = indata.flatten()
    try:
        audio_queue.put_nowait((pcm16, time.time()))
    except queue.Full:
        pass


def frame_generator(pcm16_bytes: bytes):
    for i in range(0, len(pcm16_bytes), FRAME_SIZE * BYTES_PER_SAMPLE):
        chunk = pcm16_bytes[i: i + FRAME_SIZE * BYTES_PER_SAMPLE]
        if len(chunk) < FRAME_SIZE * BYTES_PER_SAMPLE:
            return
        yield chunk


def transcribe_worker(
        oww_model: WakewordModel,
        oww_term_model: WakewordModel,
        whisper_model: WhisperModel,
        activation_kw: str,
        oww_threshold: float,
        termination_kw: str,
        command_end_silence_s: float,
        is_running: list,
        state: list,
):
    vad_model = load_silero_vad(onnx=True)
    full_buffer = np.array([], dtype=np.float32)
    speech_started = False
    last_voice_time = None

    while is_running[0]:
        try:
            try:
                pcm16, ts = audio_queue.get(timeout=0.1)
            except queue.Empty:
                pcm16 = None

            # --- Wake-word detection ---
            if state[0] == STATE_WAITING_FOR_KEYWORD and pcm16 is not None:
                act_score = oww_model.predict(pcm16).get(activation_kw, 0.0)
                term_score = oww_term_model.predict(pcm16).get(termination_kw, 0.0)
                print(f"\rOWW '{activation_kw}':{act_score:.2f}  '{termination_kw}':{term_score:.2f}", end="")
                if act_score > oww_threshold:
                    print(f"\n>>> Activated '{activation_kw}'. Start speaking.")
                    state[0] = STATE_CAPTURING_COMMAND
                    oww_model.reset()
                    full_buffer = np.array([], dtype=np.float32)
                    speech_started = False
                    last_voice_time = None
                    start_time = time.time()
                elif term_score > oww_threshold:
                    print(f"\n>>> Terminated '{termination_kw}'.")
                    result_queue.put_nowait(("TERMINATED", time.time()))
                    is_running[0] = False
                    break

            # --- Capture + Silero VAD via speech timestamps ---
            elif state[0] == STATE_CAPTURING_COMMAND:
                if pcm16 is not None:
                    # append new audio to full_buffer
                    floats = pcm16.astype(np.float32) / 32768.0
                    full_buffer = np.concatenate((full_buffer, floats))

                if full_buffer.size > 0:
                    # get all speech segments so far (in seconds)
                    speech_timestamps = get_speech_timestamps(
                        full_buffer,
                        vad_model,
                        return_seconds=True
                    )

                    if speech_timestamps:
                        speech_started = True
                        # last speech end in seconds
                        last_voice_time = speech_timestamps[-1]["end"]
                        # print(last_voice_time)
                        print(time.time() - (start_time + last_voice_time))

                if speech_started and last_voice_time is not None:
                    # how long have we been listening? (in seconds)
                    total_dur = full_buffer.shape[0] / SAMPLE_RATE
                    silence = total_dur - last_voice_time
                    if silence >= command_end_silence_s:
                        print(f"\n→ {silence:.2f}s silence → final transcription…")
                        # final high-quality pass on everything captured
                        segments, info = whisper_model.transcribe(
                            full_buffer,
                            beam_size=3
                        )
                        text = " ".join(seg.text.strip() for seg in segments).strip()
                        stt_time = time.time() - (start_time + last_voice_time)
                        print(f"Final Command: \"{text}\"")
                        result_queue.put_nowait((text, stt_time, BASELINE_RAM))
                        is_running[0] = False
                        break

        except Exception as e:
            print(f"\nError in worker: {e}", file=sys.stderr)
            is_running[0] = False
            try:
                result_queue.put_nowait(Exception(f"Worker error: {e}"))
            except queue.Full:
                pass
            break


def listen_for_keyword_oww(
        onnx_wakeword_path: str,
        onnx_term_model_path: str,
        oww_activation_keyword: str,
        whisper_model_name: str,
        termination_keyword: str,
        command_end_silence_s: float,
        oww_threshold: float,
        device_id: int,
        compute_type: str = "int8",
        device_type: str = "cpu",
        blocksize: int = config.OWW_CHUNK_SIZE,
):
    global BASELINE_RAM
    while not audio_queue.empty():
        audio_queue.get_nowait()
    while not result_queue.empty():
        result_queue.get_nowait()

    is_running = [True]
    state = [STATE_WAITING_FOR_KEYWORD]

    print("Loading activation model…")
    oww = WakewordModel([onnx_wakeword_path], inference_framework="onnx")
    print("Loading termination model…")
    oww_t = WakewordModel([onnx_term_model_path], inference_framework="onnx")

    if whisper_model_name not in _STT_MODELS:
        p = psutil.Process(os.getpid())
        before_cache = p.memory_info().rss / (1024**2)
        device = "cpu"
        compute_type = "int8"
        print(f"Loading faster-whisper model '{whisper_model_name}' on {device}/{compute_type}…")
        _STT_MODELS[whisper_model_name] = WhisperModel(
            whisper_model_name,
            device=device,
            compute_type=compute_type
        )
        after_cache = p.memory_info().rss / (1024**2)
        BASELINE_RAM = after_cache - before_cache
        print(f"Model '{whisper_model_name}' loaded and cached.")
    else:
        print(f"Reusing cached faster-whisper model '{whisper_model_name}'.")
    whisper_model = _STT_MODELS[whisper_model_name]

    print("Models ready.")

    t = threading.Thread(
        target=transcribe_worker,
        args=(
            oww, oww_t, whisper_model,
            oww_activation_keyword, oww_threshold,
            termination_keyword, command_end_silence_s,
            is_running, state
        ),
        daemon=True
    )
    t.start()

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=blocksize,
        device=device_id,
        channels=1,
        dtype="int16",
        callback=audio_callback
    )
    stream.start()
    print("Listening… (Ctrl+C to stop)")

    try:
        result = result_queue.get(block=True)
        if isinstance(result, Exception):
            raise result
        cmd, latency = result
        if cmd == "TERMINATED":
            print("Termination keyword.")
            return None
        return cmd, latency

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        is_running[0] = False
        return None

    finally:
        stream.stop()
        stream.close()
        is_running[0] = False
        t.join(timeout=1.0)
        while not audio_queue.empty():
            audio_queue.get_nowait()
        while not result_queue.empty():
            result_queue.get_nowait()
        print("Cleaned up.")
