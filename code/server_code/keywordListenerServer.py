import asyncio
import json
import time

import numpy as np

from faster_whisper import WhisperModel

# State & Config
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1
SAMPLE_RATE = 16000


# Keyword Listener Session Class
class KeywordListenerSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id
        self.audio_buffer = np.array([], dtype=np.float32)
        self.command_text_buffer = ""
        self.last_speech_time_in_buffer = 0.0
        self.command_detection_time = 0
        self.current_state = STATE_WAITING_FOR_KEYWORD
        self.is_processing = False
        self.processing_task = None
        self.model = None
        self.vad_params = {
            'threshold': config.get('vad_threshold', 0.5),
            'min_silence_duration_ms': config.get('min_silence_ms', 500)
        }
        self.buffer_threshold_frames = int(config.get('buffer_size_s', 3.0) * SAMPLE_RATE)
        self.activation_keyword_lower = config['activation_keyword'].lower().strip()
        self.termination_keyword_lower = config['termination_keyword'].lower().strip()
        self.command_end_silence_s = config['command_end_silence_s']

        print(f"[{self.session_id}] Session created. Config: {config}")

    # Loads the required Whisper model for the session.
    async def initialize_model(self):
        model_name = self.config.get("stt_model")
        self.model = WhisperModel(model_name, device="cuda", compute_type="float16")
        return True

    # Appends audio chunk and triggers processing.
    async def process_audio_chunk(self, chunk):
        try:
            new_audio = np.frombuffer(chunk, dtype=np.float32)
            self.audio_buffer = np.concatenate((self.audio_buffer, new_audio))
        except Exception as e:
            print(f"[{self.session_id}] Error converting audio chunk: {e}")
            return

        should_transcribe = False
        if self.current_state == STATE_CAPTURING_COMMAND and len(self.audio_buffer) > SAMPLE_RATE * 0.3:
            should_transcribe = True
        elif self.current_state == STATE_WAITING_FOR_KEYWORD and len(self.audio_buffer) >= self.buffer_threshold_frames:
            should_transcribe = True

        if should_transcribe and not self.is_processing:
            self.is_processing = True
            self.processing_task = asyncio.ensure_future(self._run_transcription_logic())

    # Core transcription and state logic.
    async def _run_transcription_logic(self):
        buffer_to_process = self.audio_buffer.copy()
        clear_main_buffer_after = (self.current_state == STATE_WAITING_FOR_KEYWORD)

        print(
            f"[{self.session_id}] Processing buffer ({len(buffer_to_process) / SAMPLE_RATE:.1f}s)... State: {self.current_state}")
        try:

            segments, info = self.model.transcribe(
                buffer_to_process,
                beam_size=5,
                vad_filter=True,
                vad_parameters=self.vad_params
            )

            speech_detected_in_this_pass = False

            for i, segment in enumerate(segments):
                segment_text = segment.text.strip()
                print(segment_text)
                if not segment_text: continue

                speech_detected_in_this_pass = True
                segment_text_lower = segment_text.lower().replace(',', '').replace('.', '')
                last_segment_end_time = segment.end

                # State: Waiting
                if self.current_state == STATE_WAITING_FOR_KEYWORD:
                    if self.termination_keyword_lower in segment_text_lower:
                        print(f"[{self.session_id}] Termination keyword detected.")
                        await self.send_result(None, 0)  # Send None for termination
                        return

                    if self.activation_keyword_lower in segment_text_lower:
                        print(f"[{self.session_id}] Activation keyword detected.")
                        self.current_state = STATE_CAPTURING_COMMAND
                        keyword_index = segment_text_lower.find(self.activation_keyword_lower)
                        command_part = segment_text[keyword_index:].strip()
                        self.command_text_buffer = command_part if command_part else ""
                        print(f"[{self.session_id}] Command buffer started: '{self.command_text_buffer}'")
                        self.last_speech_time_in_buffer = last_segment_end_time

                # State: Capturing
                elif self.current_state == STATE_CAPTURING_COMMAND:
                    self.command_text_buffer = segment_text
                    self.command_text_buffer = self.command_text_buffer.strip()
                    self.last_speech_time_in_buffer = last_segment_end_time

            # Post-Segment Logic
            if self.current_state == STATE_CAPTURING_COMMAND:
                processed_duration_s = info.duration
                silence_duration_at_end = processed_duration_s - self.last_speech_time_in_buffer

                if silence_duration_at_end < 0.2:
                    self.command_detection_time = time.time()
                elif silence_duration_at_end > 0.2 and self.command_detection_time == 0:
                    self.command_detection_time = time.time()

                print(
                    f"[{self.session_id}] Silence check: Last speech @ {self.last_speech_time_in_buffer:.2f}s, Processed: {processed_duration_s:.2f}s, Silence: {silence_duration_at_end:.2f}s")

                if speech_detected_in_this_pass and silence_duration_at_end >= self.command_end_silence_s:
                    final_command = self.command_text_buffer.strip()
                    print(f"[{self.session_id}] End of command detected. Final: \"{final_command}\"")
                    result_received_time = time.time()
                    silence_to_return_duration = result_received_time - self.command_detection_time
                    await self.send_result(final_command, silence_to_return_duration)
                    return
                else:
                    print(f"[{self.session_id}] Continuing command capture...")
                    clear_main_buffer_after = False

            # Buffer Management
            if clear_main_buffer_after:
                print(f"[{self.session_id}] Clearing buffer after waiting.")
                self.audio_buffer = np.array([], dtype=np.float32)
                self.command_text_buffer = ""
                self.last_speech_time_in_buffer = 0.0

        except Exception as e:
            print(f"[{self.session_id}] Error during transcription logic: {e}")

        finally:
            self.is_processing = False

    # Sends the final result JSON to the client and closes.
    async def send_result(self, command, silence_to_return_duration):
        result_data = {
            "status": "result" if command is not None else "terminated",
            "command": command,
            "time": silence_to_return_duration
        }
        try:
            await self.websocket.send(json.dumps(result_data))
            print(f"[{self.session_id}] Sent final result: {result_data}")
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {e}")


# Manages a single client's keyword listening session.
async def handle_keyword_listener_connection(websocket, config, active_listeners_dict):
    session_id = f"{websocket.remote_address}"
    session = KeywordListenerSession(websocket, config, session_id)

    if not await session.initialize_model():
        return

    active_listeners_dict[websocket] = session
    print(f"Listener session started for {session_id}.")

    try:
        await websocket.send(json.dumps({"status": "listening"}))

        async for message in websocket:
            if isinstance(message, bytes):
                await session.process_audio_chunk(message)
            else:
                print(f"[{session_id}] Warning: Received non-bytes message during stream: {message[:100]}")

        print(f"[{session_id}] Client disconnected before session completion.")

    except Exception as e:
        print(f"[{session_id}] Unexpected error in listener handler: {e}")
        if websocket:
            await websocket.close(1011, "Unexpected server error")
    finally:
        # Cleanup Session
        print(f"Cleaning up listener session for {session_id}")
        if session.processing_task and not session.processing_task.done():
            session.processing_task.cancel()
            print(f"[{session_id}] Cancelled ongoing processing task during cleanup.")
        removed_session = active_listeners_dict.pop(websocket, None)
        if removed_session:
            print(f"Removed listener session {session_id}. Remaining sessions: {len(active_listeners_dict)}")
        else:
            print(f"Warning: Session {session_id} not found in active dictionary during cleanup.")
        if websocket:
            await websocket.close(code=1001, reason="Session ended")
