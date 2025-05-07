import asyncio
import json
import time
import numpy as np
import websockets
import webrtcvad
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000  # must match client
FRAME_MS = 20
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)  # e.g. 320 samples
BYTES_PER_SAMPLE = 2                            # 16-bit PCM


def frame_generator(raw_bytes: bytes):
    """
    Yield consecutive 20ms chunks as raw 16-bit PCM bytes for VAD.
    """
    for i in range(0, len(raw_bytes), FRAME_SIZE * BYTES_PER_SAMPLE):
        chunk = raw_bytes[i : i + FRAME_SIZE * BYTES_PER_SAMPLE]
        if len(chunk) < FRAME_SIZE * BYTES_PER_SAMPLE:
            return
        yield chunk


class CommandStreamingSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id

        # WebRTC VAD setup
        vad_mode = config.get("vad_mode", 2)
        self.vad = webrtcvad.Vad(vad_mode)

        # Buffers / state
        self.speech_buffer = np.array([], dtype=np.float32)
        self.speech_started = False
        self.last_voice_time = None

        # Silence threshold for end-of-command
        self.command_end_silence_s = config.get("command_end_silence_s", 1.5)

        # Final STT model name
        self.stt_model_name = config.get("stt_model")
        self.model_final = None

        self.session_ended = False
        self.processing_task = None

        print(
            f"[{self.session_id}] Session created. "
            f"Silence threshold: {self.command_end_silence_s}s, VAD mode: {vad_mode}, "
            f"STT model: {self.stt_model_name}"
        )

    async def initialize_models(self):
        print(f"[{self.session_id}] Loading Whisper model '{self.stt_model_name}' (cuda, float16)...")
        self.model_final = WhisperModel(
            self.stt_model_name,
            device="cuda",
            compute_type="float16"
        )
        print(f"[{self.session_id}] Whisper model loaded successfully.")

    async def process_audio_chunk(self, chunk_bytes):
        if self.session_ended:
            return

        # 1) Decode float32 PCM
        pcm_f32 = np.frombuffer(chunk_bytes, dtype=np.float32)

        # 2) Convert to 16-bit PCM for VAD
        pcm16 = (pcm_f32 * 32768).astype(np.int16)
        raw_bytes = pcm16.tobytes()

        # 3) VAD: append only speech frames
        for frame in frame_generator(raw_bytes):
            if self.vad.is_speech(frame, SAMPLE_RATE):
                if not self.speech_started:
                    self.speech_started = True
                    print(f"[{self.session_id}] Speech started.")
                self.last_voice_time = time.monotonic()
                # back to float32 and buffer it
                ints = np.frombuffer(frame, dtype=np.int16)
                self.speech_buffer = np.concatenate((
                    self.speech_buffer,
                    ints.astype(np.float32) / 32768.0
                ))

        # 4) Check for end‐of‐command by silence
        if self.speech_started and self.last_voice_time is not None:
            silence = time.monotonic() - self.last_voice_time
            if silence >= self.command_end_silence_s:
                print(
                    f"[{self.session_id}] Silence {silence:.2f}s ≥ "
                    f"{self.command_end_silence_s}s → final transcription."
                )
                # Schedule final transcription
                if not self.processing_task:
                    self.processing_task = asyncio.create_task(self._run_final_transcription())

    async def _run_final_transcription(self):
        if self.session_ended:
            return

        duration_s = len(self.speech_buffer) / SAMPLE_RATE
        print(f"[{self.session_id}] Running final transcription on {duration_s:.2f}s of audio...")
        start_time = time.time()

        # Single, high-quality pass
        segments, info = self.model_final.transcribe(
            self.speech_buffer,
            beam_size=5,
            vad_filter=False
        )
        elapsed = time.time() - start_time

        # Collect text
        final_text = " ".join(seg.text.strip() for seg in segments).strip()
        print(f"[{self.session_id}] Final text: \"{final_text}\" (STT time: {elapsed:.2f}s)")

        # Send and close
        await self.send_result(status="result", command=final_text, time_val=elapsed)

    async def send_result(self, status, command, time_val):
        if self.session_ended:
            return

        print(f"[{self.session_id}] Sending result: {status}, command={command}")
        self.session_ended = True

        result_data = {
            "status": status,
            "command": command,
            "time": time_val
        }

        try:
            await self.websocket.send(json.dumps(result_data))
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {e}")
        finally:
            await self.websocket.close(code=1000, reason="Result sent")
            print(f"[{self.session_id}] Connection closed.")


async def handle_command_streaming_connection(websocket, config, active_listeners_dict):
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
