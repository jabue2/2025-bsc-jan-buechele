import asyncio
import json
import os
import time
import numpy as np
import websockets
from silero_vad import load_silero_vad, get_speech_timestamps
from faster_whisper import WhisperModel
import code_directory.config as configs

import pynvml

pynvml.nvmlInit()
_nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)


def _get_proc_gpu_mem(pid: int) -> int:
    """
    Retrieves the GPU memory usage for a process by its PID. This function leverages the
    NVIDIA Management Library (NVML) to find and return the memory consumed by the specified
    process on a graphics device.

    :param pid: Process ID.
    :return: GPU memory used by the process in bytes, or 0 if the PID is not associated with any GPU process.
    """
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(_nvml_handle)
    except AttributeError:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses_v2(_nvml_handle)
    for pi in procs:
        if pi.pid == pid:
            return pi.usedGpuMemory
    return 0


PYTHON_PID = os.getpid()

_STT_MODELS: dict[str, WhisperModel] = {}

SAMPLE_RATE = configs.SAMPLE_RATE
COMMAND_END_SILENCE_S = configs.COMMAND_END_SILENCE


class CommandStreamingSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id

        self.vad_model = load_silero_vad()

        self.baseline_stt = 0
        self.delta_stt = 0

        # Buffers / state
        self.full_buffer = np.array([], dtype=np.float32)
        self.speech_started = False
        self.last_voice_time = None
        self._last_vad_end = 0.0

        # Silence threshold for end‐of‐command
        self.command_end_silence_s = config.get("command_end_silence_s")

        # STT model name
        self.stt_model_name = config.get("stt_model")
        self.model_final = None

        self.session_ended = False
        self.processing_task = None

        print(
            f"[{self.session_id}] Session created. "
            f"Silence threshold: {self.command_end_silence_s}s, "
            f"STT model: {self.stt_model_name}"
        )

    async def initialize_models(self):
        """
        Load or reuse a cached WhisperModel.
        """
        name = self.stt_model_name
        if name not in _STT_MODELS:
            before_cache = _get_proc_gpu_mem(PYTHON_PID)
            device = "cuda"
            compute_type = "float16"
            print(f"[{self.session_id}] Loading faster-whisper model '{name}' on {device}/{compute_type}…")
            _STT_MODELS[name] = WhisperModel(
                name,
                device=device,
                compute_type=compute_type
            )
            after_cache = _get_proc_gpu_mem(PYTHON_PID)
            self.baseline_stt = after_cache - before_cache
            print(f"[{self.session_id}] Model '{name}' loaded and cached.")
        else:
            print(f"[{self.session_id}] Reusing cached faster-whisper model '{name}'.")
        self.model_final = _STT_MODELS[name]

    async def process_audio_chunk(self, chunk_bytes: bytes):
        """
        Processes an incoming audio chunk, appending it to a buffer and detecting speech segments
        using ONNX Silero VAD. It manages speech states, handling speech start events and detecting command end
        based on silence duration.

        :param chunk_bytes: Audio data portion in bytes.
        :return: None
        """
        if self.session_ended:
            return

        # 1. raw chunk is float32 PCM
        pcm_f32 = np.frombuffer(chunk_bytes, dtype=np.float32)

        # 2. append to full buffer
        self.full_buffer = np.concatenate((self.full_buffer, pcm_f32))

        # 3. run ONNX Silero VAD over entire buffer
        speech_timestamps = get_speech_timestamps(
            self.full_buffer,
            self.vad_model,
            return_seconds=True
        )

        new_segments = [s for s in speech_timestamps if s["end"] > self._last_vad_end]
        if new_segments:
            self._last_vad_end = new_segments[-1]["end"]
            if not self.speech_started:
                self.speech_started = True
                print(f"[{self.session_id}] Speech started.")
            # mark the last time we saw speech
            self.last_voice_time = time.time()

        # 4. check for end‐of‐command by silence
        if self.speech_started and self.last_voice_time is not None:
            silence = time.time() - self.last_voice_time
            if silence >= self.command_end_silence_s:
                print(
                    f"[{self.session_id}] Silence {silence:.2f}s ≥ "
                    f"{self.command_end_silence_s}s → scheduling final transcription."
                )
                if not self.processing_task:
                    # pass the wall‐clock of last speech so we can compute latency
                    self.processing_task = asyncio.create_task(
                        self._run_final_transcription(self.last_voice_time)
                    )

    async def _run_final_transcription(self, last_voice_time: float):
        """
        Executes final speech-to-text transcription on a recorded audio buffer.
        It uses the specified transcription model with beam search to generate text,
        outputs the result, and logs processing time and GPU memory usage. Resets internal speech
        processing states upon completion.

        :param last_voice_time: Timestamp of last detected voice activity (seconds).
        :return: None
        """
        if self.session_ended:
            return
        before_stt = _get_proc_gpu_mem(PYTHON_PID)
        duration_s = len(self.full_buffer) / SAMPLE_RATE
        print(f"[{self.session_id}] Running final transcription on {duration_s:.2f}s of audio...")

        segments, info = self.model_final.transcribe(
            self.full_buffer,
            beam_size=5
        )
        final_text = " ".join(seg.text.strip() for seg in segments).strip()
        after_stt = _get_proc_gpu_mem(PYTHON_PID)
        self.delta_stt = after_stt - before_stt
        elapsed = time.time() - last_voice_time

        print(f"[{self.session_id}] Final text: \"{final_text}\" (STT time: {elapsed:.2f}s)")

        await self.send_result(status="result", command=final_text, time_val=elapsed)
        self.full_buffer = np.zeros((0,), dtype=np.float32)
        self.speech_started = False
        self.last_voice_time = None
        self.processing_task = None

    async def send_result(self, status, command, time_val):
        """
        Sends the result data to the client through the WebSocket connection. This method prepares the result
        data and sends it as a JSON object once the task is completed.

        :param status: Status of the result to be sent
        :param command: The command string to be included in the result
        :param time_val: A numerical value representing the time to be associated with the result
        :return: None
        """
        if self.session_ended:
            return

        print(f"[{self.session_id}] Sending result: {status}, command={command}")
        self.session_ended = True

        result_data = {
            "status": status,
            "command": command,
            "time": time_val,
            "time_sent": time.time(),
            "baseline_stt": self.baseline_stt / (1024 ** 2),
            "delta_stt": self.delta_stt / (1024 ** 2)
        }

        try:
            await self.websocket.send(json.dumps(result_data))
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {e}")
        finally:
            await self.websocket.close(code=1000, reason="Result sent")
            print(f"[{self.session_id}] Connection closed.")


async def handle_command_streaming_connection(websocket, config, active_listeners_dict):
    """
    Handles a streaming connection for command processing. This function initializes a
    command streaming session, continuously processes incoming messages from the websocket,
    and ensures proper cleanup once the session ends or an error occurs. The session uses
    an active listener dictionary to track ongoing connections.

    :param websocket: The websocket connection used for communication
        with the client.
    :param config: Configuration object containing required settings for
        the session.
    :param active_listeners_dict: Dictionary mapping active websocket
        connections to their associated streaming sessions.
    :return: None
    """
    session_id = f"{websocket.remote_address}"
    session = CommandStreamingSession(websocket, config, session_id)

    try:
        await session.initialize_models()
        active_listeners_dict[websocket] = session

        print(f"[{session_id}] Session started. Active sessions: {len(active_listeners_dict)}")
        await websocket.send(json.dumps({"status": "listening_for_command"}))

        async for message in websocket:
            if session.session_ended:
                break
            if isinstance(message, bytes):
                await session.process_audio_chunk(message)

    except websockets.exceptions.ConnectionClosedOK:
        print(f"[{session_id}] Client closed connection cleanly.")
    except Exception as e:
        print(f"[{session_id}] Error in handler: {e}")
        if websocket:
            await websocket.close(code=1011, reason=str(e))
    finally:
        print(f"[{session_id}] Cleaning up session.")
        session.session_ended = True
        if session.processing_task:
            session.processing_task.cancel()
        active_listeners_dict.pop(websocket, None)
        if websocket:
            await websocket.close(code=1001, reason="Session ended")
        print(f"[{session_id}] Cleanup complete.")
