import asyncio
import json
import time
import numpy as np
from faster_whisper import WhisperModel
import websockets

SAMPLE_RATE = 16000  # Should match client


# Session Class using Continuous Transcription on Chunks
class CommandStreamingSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id
        self.audio_buffer = np.array([], dtype=np.float32)
        self.command_text_buffer = ""
        self.is_processing = False
        self.processing_task = None
        self.session_ended = False
        self.speech_has_started = False
        self.last_speech_detected_time = None
        self.last_segment_text = ""
        self.model = None
        self.vad_params = {
            'threshold': config.get('vad_threshold'),
            'min_silence_duration_ms': config.get('min_silence_ms')
        }

        # Transcription processing threshold (Chunk Size)
        self.transcribe_buffer_seconds = config.get('buffer_size_s')
        self.transcribe_threshold_frames = int(self.transcribe_buffer_seconds * SAMPLE_RATE)
        self.min_process_frames = int(0.5 * SAMPLE_RATE)
        if self.transcribe_threshold_frames < self.min_process_frames:
            self.transcribe_threshold_frames = self.min_process_frames

        # Overlap configuration (how much audio to keep from previous chunk)
        self.overlap_seconds = 0.4
        self.overlap_frames = int(self.overlap_seconds * SAMPLE_RATE)

        # Termination Keyword & End-of-Command Silence
        self.termination_keyword_lower = config.get('termination_keyword').lower().strip()
        self.command_end_silence_s = config.get('command_end_silence_s')

        print(
            f"[{self.session_id}] Command Streaming Session created. "
            f"Termination: '{self.termination_keyword_lower}', "
            f"End Silence: {self.command_end_silence_s}s, "
            f"VAD Thresh: {self.vad_params['threshold']}, VAD Min Silence: {self.vad_params['min_silence_duration_ms']}ms, "
            f"STT Model: {config.get('stt_model')}, "
            f"Process Chunk Threshold: {self.transcribe_threshold_frames / SAMPLE_RATE:}s, "
            f"Overlap: {self.overlap_seconds:.1f}s")

    # Loads the Whisper model.
    async def initialize_model(self):
        model_name = self.config.get("stt_model")
        print(f"[{self.session_id}] Loading Whisper model: {model_name} (Device: cuda, Compute: float16)")
        self.model = WhisperModel(model_name, device="cuda", compute_type="float16")
        print(f"[{self.session_id}] Whisper model loaded successfully.")

    # Appends audio chunk and triggers processing if threshold met.
    async def process_audio_chunk(self, chunk_bytes):
        if self.session_ended: return
        new_audio = np.frombuffer(chunk_bytes, dtype=np.float32)
        if new_audio.size == 0: return
        self.audio_buffer = np.concatenate((self.audio_buffer, new_audio))

        should_transcribe = (len(self.audio_buffer) >= self.transcribe_threshold_frames)
        if should_transcribe and not self.is_processing:
            if self.processing_task and not self.processing_task.done(): print(
                f"[{self.session_id}] Warning: Transcription already in progress."); return
            self.is_processing = True
            self.processing_task = asyncio.create_task(self._run_transcription_logic())
            try:
                await asyncio.wait_for(self.processing_task, timeout=None)
            except Exception as task_err:
                print(f"[{self.session_id}] Error occurred in processing task: {task_err}")
            finally:
                if not self.session_ended: self.is_processing = False

    # Runs transcription and checks for accumulated silence.
    async def _run_transcription_logic(self):
        if self.session_ended: print(
            f"[{self.session_id}] Transcription logic entered but session already ended."); return

        buffer_to_process = self.audio_buffer.copy()
        frames_in_this_pass = len(buffer_to_process)
        clear_main_buffer_after = False

        if frames_in_this_pass < self.min_process_frames: print(
            f"[{self.session_id}] Buffer too short ({frames_in_this_pass / SAMPLE_RATE:.2f}s)."); return

        print(f"[{self.session_id}] Starting transcription on buffer ({frames_in_this_pass / SAMPLE_RATE:.1f}s)...")
        transcription_start_time = time.time()

        try:
            print(f"[{self.session_id}] Using initial_prompt: \"{self.last_segment_text}\"")
            segments_generator, info = self.model.transcribe(
                buffer_to_process,
                beam_size=5,
                vad_filter=True,
                vad_parameters=self.vad_params,
                initial_prompt=self.last_segment_text
            )
            duration_processed = info.duration
            print(
                f"[{self.session_id}] Whisper Info: Processed Duration={duration_processed:.2f}s")

            current_pass_text = ""
            speech_detected_in_this_pass = False
            last_segment_in_pass_obj = None  # Store the last segment object

            # Consume generator to process and find last segment text
            segments_list = list(segments_generator)

            for segment in segments_list:
                if self.session_ended: return
                segment_text = segment.text.strip()
                print(f"[{self.session_id}] Segment: \"{segment_text}\" [{segment.start:.2f}s -> {segment.end:.2f}s]")
                if not segment_text: continue
                speech_detected_in_this_pass = True
                current_pass_text += segment_text + " "
                last_segment_in_pass_obj = segment  # Keep track of the last segment

            transcription_end_time = time.time()
            print(
                f"[{self.session_id}] Transcription pass took {transcription_end_time - transcription_start_time:.2f}s")

            # Append text from this pass to the overall buffer
            if current_pass_text:
                self.command_text_buffer += current_pass_text
                self.command_text_buffer = " ".join(self.command_text_buffer.split())
                print(f"[{self.session_id}] Updated command buffer: \"{self.command_text_buffer}\"")

            if last_segment_in_pass_obj and last_segment_in_pass_obj.text.strip():
                self.last_segment_text = last_segment_in_pass_obj.text.strip()
            elif not speech_detected_in_this_pass:
                self.last_segment_text = ""  # Clear prompt if silence detected

            # Silence Accumulation Logic
            if speech_detected_in_this_pass:
                self.speech_has_started = True
                self.last_speech_detected_time = time.monotonic()
                print(f"[{self.session_id}] Speech detected in pass. Resetting silence timer.")
                command_text_lower = self.command_text_buffer.lower().replace(',', '').replace('.', '')
                if self.termination_keyword_lower and self.termination_keyword_lower in command_text_lower:
                    print(f"[{self.session_id}] Termination keyword detected after speech update.")
                    await self.send_result(status="terminated", command=None, time_val=0)
                    return
            else:
                if self.speech_has_started and self.last_speech_detected_time is not None:
                    current_silence_duration = time.monotonic() - self.last_speech_detected_time
                    print(
                        f"[{self.session_id}] No speech in pass. Accumulated silence: {current_silence_duration:.2f}s (Threshold: {self.command_end_silence_s}s)")
                    if current_silence_duration >= self.command_end_silence_s:
                        final_command = self.command_text_buffer.strip()
                        if final_command:
                            print(
                                f"[{self.session_id}] End of command detected by accumulated silence. Final: \"{final_command}\"")
                            result_latency = current_silence_duration
                            await self.send_result(status="result", command=final_command, time_val=result_latency)
                            return
                        else:
                            print(
                                f"[{self.session_id}] Accumulated silence detected, but command buffer empty. Terminating.")
                            await self.send_result(status="terminated", command=None, time_val=0)
                            return
                else:
                    print(f"[{self.session_id}] No speech in pass, silence detection not active.")
            # End Silence Logic

            # Buffer Management
            if not clear_main_buffer_after:
                # Calculate trim based on frames processed minus desired overlap
                frames_to_trim = max(0, frames_in_this_pass - self.overlap_frames)  # Use self.overlap_frames

                if len(self.audio_buffer) >= frames_to_trim:
                    print(
                        f"[{self.session_id}] Trimming {frames_to_trim / SAMPLE_RATE:.2f}s from buffer start (keeping {self.overlap_seconds:.2f}s overlap).")
                    self.audio_buffer = self.audio_buffer[frames_to_trim:]
                else:
                    print(f"[{self.session_id}] Warning: Trimming inconsistency? Clearing buffer.")
                    self.audio_buffer = np.array([], dtype=np.float32)
                    self.command_text_buffer = ""
                    self.last_segment_text = ""

                # Max buffer check
                max_buffer_frames = int(60 * SAMPLE_RATE)
                if len(self.audio_buffer) > max_buffer_frames:
                    print(
                        f"[{self.session_id}] Warning: Buffer exceeds max size ({len(self.audio_buffer) / SAMPLE_RATE:.1f}s). Trimming oldest.")
                    self.audio_buffer = self.audio_buffer[-max_buffer_frames:]

            else:  # Clear buffer fully if command finalized
                print(f"[{self.session_id}] Clearing main audio buffer post-finalization.")
                self.audio_buffer = np.array([], dtype=np.float32)
                self.command_text_buffer = ""
                self.speech_has_started = False
                self.last_speech_detected_time = None
                self.last_segment_text = ""

        except Exception as e:
            print(f"[{self.session_id}] Error during transcription logic: {type(e).__name__} - {e}")

    # Sends the final result JSON to the client.
    async def send_result(self, status, command, time_val):
        if self.session_ended: print(f"[{self.session_id}] send_result called but session already ended."); return
        self.session_ended = True
        print(f"[{self.session_id}] Marking session as ended and sending result.")
        self.is_processing = False
        if not self.websocket: print(f"[{self.session_id}] Cannot send result, websocket closed."); return
        result_data = {"status": status, "command": command, "time": time_val}
        try:
            await self.websocket.send(json.dumps(result_data))
            print(f"[{self.session_id}] Sent final result: {result_data}")
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {e}")
        finally:
            if self.websocket: await self.websocket.close(code=1000, reason=f"Result sent: {status}"); print(
                f"[{self.session_id}] Websocket closed after attempting send.")


# Handler function
async def handle_command_streaming_connection(websocket, config, active_listeners_dict):
    session_id = f"{websocket.remote_address}"
    session = None
    try:
        session = CommandStreamingSession(websocket, config, session_id)
        await session.initialize_model()
        active_listeners_dict[websocket] = session
        print(f"Command streaming session started for {session_id}. Total sessions: {len(active_listeners_dict)}")
        await websocket.send(json.dumps({"status": "listening_for_command"}))
        print(f"[{session_id}] Sent acknowledgment: listening_for_command")
        async for message in websocket:
            if session and session.session_ended: print(f"[{session_id}] Session ended. Stopping receive loop."); break
            if isinstance(message, bytes):
                if session: await session.process_audio_chunk(message)
        print(f"[{session_id}] Audio receiving loop finished.")
    except websockets.exceptions.ConnectionClosedOK:
        print(f"[{session_id}] Client closed connection cleanly.")
    except asyncio.CancelledError:
        print(f"[{session_id}] Handler task cancelled.")
        raise
    except Exception as e:
        print(f"[{session_id}] Unexpected error in handler: {type(e).__name__} - {e}")
        if websocket: await websocket.close(code=1011, reason=f"Handler error: {e}")
    finally:
        print(f"Cleaning up session for {session_id}")
        if session and session.processing_task and not session.processing_task.done():
            session.processing_task.cancel()
            print(f"[{session_id}] Cancelled processing task.")
            await asyncio.wait_for(session.processing_task, timeout=0.5)

        removed = active_listeners_dict.pop(websocket, None)
        if removed:
            print(f"Removed session {session_id}. Remaining: {len(active_listeners_dict)}")
        if websocket: await websocket.close(code=1001, reason="Session ended")
        print(f"[{session_id}] Cleanup complete.")
