import asyncio
import json
import time
import numpy as np
from faster_whisper import WhisperModel
import websockets  # For exception types

SAMPLE_RATE = 16000  # Should match client


# Simplified Session Class for Command Streaming
class CommandStreamingSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id
        self.audio_buffer = np.array([], dtype=np.float32)
        self.command_text_buffer = ""
        self.last_speech_time_in_buffer = 0.0
        self.command_detection_time = 0
        self.is_processing = False
        self.processing_task = None
        self.model = None  # Loaded in initialize_model
        self.vad_params = {
            'threshold': config.get('vad_threshold'),
            'min_silence_duration_ms': config.get('min_silence_ms')
        }
        self.transcribe_buffer_seconds = config.get('server_process_chunk_s')
        self.transcribe_threshold_frames = int(self.transcribe_buffer_seconds * SAMPLE_RATE)
        self.termination_keyword_lower = config.get('termination_keyword').lower().strip()
        self.command_end_silence_s = config.get('command_end_silence_s')
        print(f"[{self.session_id}] Command Streaming Session created. "
              f"Termination: '{self.termination_keyword_lower}', "
              f"End Silence: {self.command_end_silence_s}s, "
              f"VAD Thresh: {self.vad_params['threshold']}, "
              f"VAD Min Silence: {self.vad_params['min_silence_duration_ms']}ms, "
              f"STT Model: {config.get('stt_model', 'base.en')}, "
              f"Process Chunk: {self.transcribe_buffer_seconds}s")

    # Loads the required Whisper model for the session. (Unchanged)
    async def initialize_model(self):
        model_name = self.config.get("stt_model")
        compute_type = self.config.get("compute_type", "float16")
        device = self.config.get("device", "cuda")
        print(f"[{self.session_id}] Loading Whisper model: {model_name} (Device: {device}, Compute: {compute_type})")
        self.model = WhisperModel(model_name, device=device, compute_type=compute_type)
        print(f"[{self.session_id}] Whisper model loaded successfully.")
        return True

    # Appends audio chunk and triggers processing.
    async def process_audio_chunk(self, chunk):
        try:
            new_audio = np.frombuffer(chunk, dtype=np.float32)
            self.audio_buffer = np.concatenate((self.audio_buffer, new_audio))
        except Exception as e:
            print(f"[{self.session_id}] Error converting/appending audio chunk: {e}")
            return

        # Simplified: Trigger transcription if enough data and not already processing
        should_transcribe = (len(self.audio_buffer) >= self.transcribe_threshold_frames)

        if should_transcribe and not self.is_processing:
            if self.processing_task and not self.processing_task.done():
                # This should ideally not happen often if processing waits, but safety check
                print(f"[{self.session_id}] Warning: Transcription already in progress. Skipping trigger.")
            else:
                self.is_processing = True
                self.processing_task = asyncio.create_task(self._run_transcription_logic())
                try:
                    # Wait for the task to complete before accepting more chunks for processing trigger
                    # This prevents queueing up many transcriptions on overlapping data
                    await asyncio.wait_for(self.processing_task, timeout=None)
                except asyncio.CancelledError:
                    print(f"[{self.session_id}] Processing task cancelled.")
                except Exception as task_err:
                    print(f"[{self.session_id}] Error occurred in processing task: {task_err}")
                finally:
                    self.is_processing = False  # Reset flag after task finishes/fails/cancels

    # Core transcription and state logic (Simplified: Only command capture logic remains)
    async def _run_transcription_logic(self):
        buffer_to_process = self.audio_buffer.copy()
        clear_main_buffer_after = False  # Flag to clear buffer after processing

        if len(buffer_to_process) < SAMPLE_RATE * 0.2:
            print(f"[{self.session_id}] Buffer too short ({len(buffer_to_process) / SAMPLE_RATE:.2f}s). Skipping.")
            return

        print(f"[{self.session_id}] Starting transcription on buffer ({len(buffer_to_process) / SAMPLE_RATE:.1f}s)...")
        transcription_start_time = time.time()

        try:
            segments_generator, info = self.model.transcribe(
                buffer_to_process, beam_size=5, vad_filter=True, vad_parameters=self.vad_params
            )
            duration_processed = info.duration
            print(f"[{self.session_id}] Whisper Info: Duration={duration_processed:.2f}s")

            current_pass_text = ""
            last_segment_end_time = 0.0
            speech_detected_in_this_pass = False

            for segment in segments_generator:
                segment_text = segment.text.strip()
                print(f"[{self.session_id}] Segment: \"{segment_text}\" [{segment.start:.2f}s -> {segment.end:.2f}s]")
                if not segment_text: continue
                speech_detected_in_this_pass = True
                current_pass_text += segment_text + " "
                last_segment_end_time = segment.end

            # Post-Segment Loop Logic
            transcription_end_time = time.time()
            print(
                f"[{self.session_id}] Transcription pass took {transcription_end_time - transcription_start_time:.2f}s")

            # Update command buffer based on this pass's transcription
            self.command_text_buffer = current_pass_text.strip()
            print(f"[{self.session_id}] Current command buffer: \"{self.command_text_buffer}\"")

            if speech_detected_in_this_pass:
                self.last_speech_time_in_buffer = last_segment_end_time
                if self.command_detection_time == 0:  # Mark time approx when first speech detected
                    self.command_detection_time = time.time() - (duration_processed - last_segment_end_time)

                # Check for Termination Keyword
                command_text_lower = self.command_text_buffer.lower().replace(',', '').replace('.', '')
                if self.termination_keyword_lower and self.termination_keyword_lower in command_text_lower:
                    print(f"[{self.session_id}] Termination keyword detected within command.")
                    await self.send_result(status="terminated", command=None, time_val=0)
                    clear_main_buffer_after = True
                    return  # Stop processing

            # Check for End of Command Silence
            silence_duration_at_end = duration_processed - self.last_speech_time_in_buffer if speech_detected_in_this_pass else duration_processed
            print(
                f"[{self.session_id}] Silence check: Last speech @ {self.last_speech_time_in_buffer:.2f}s, Processed Duration: {duration_processed:.2f}s, Effective Silence: {silence_duration_at_end:.2f}s")

            # Finalize command if silence detected AND we have some command text
            if self.command_text_buffer and silence_duration_at_end >= self.command_end_silence_s:
                final_command = self.command_text_buffer.strip()
                print(f"[{self.session_id}] End of command detected by silence. Final: \"{final_command}\"")
                result_latency = time.time() - self.command_detection_time if self.command_detection_time else 0
                await self.send_result(status="result", command=final_command, time_val=result_latency)
                clear_main_buffer_after = True
                return
            else:
                # Continue capture
                if not self.command_text_buffer:
                    print(f"[{self.session_id}] No command text captured yet, continuing...")
                else:
                    print(
                        f"[{self.session_id}] Insufficient silence ({silence_duration_at_end:.2f}s < {self.command_end_silence_s}s), continuing capture...")
                clear_main_buffer_after = False  # Keep buffer

            # Buffer Management
            if clear_main_buffer_after:
                print(f"[{self.session_id}] Clearing main audio buffer.")
                self.audio_buffer = np.array([], dtype=np.float32)
                self.command_text_buffer = ""
                self.last_speech_time_in_buffer = 0.0
                self.command_detection_time = 0
            else:
                # Optional: Trim buffer if it gets too large
                max_buffer_frames = int(self.config.get('max_buffer_s', 60) * SAMPLE_RATE)
                if len(self.audio_buffer) > max_buffer_frames:
                    print(
                        f"[{self.session_id}] Warning: Buffer exceeds max size ({len(self.audio_buffer) / SAMPLE_RATE:.1f}s). Trimming oldest.")
                    self.audio_buffer = self.audio_buffer[-max_buffer_frames:]

        except Exception as e:
            print(f"[{self.session_id}] Error during transcription logic: {type(e).__name__} - {e}")
            import traceback;
            traceback.print_exc()
            # Consider sending error or just closing
            # await self.send_result(status="error", command=f"Transcription error: {e}", time_val=0)
            # return

    # Sends the final result JSON to the client. (Unchanged)
    async def send_result(self, status, command, time_val):
        if not self.websocket.open: print(f"[{self.session_id}] Cannot send result, websocket closed."); return
        result_data = {"status": status, "command": command, "time": time_val}
        try:
            await self.websocket.send(json.dumps(result_data))
            print(f"[{self.session_id}] Sent final result: {result_data}")
            await self.websocket.close(code=1000, reason=f"Result sent: {status}")
        except websockets.exceptions.ConnectionClosed:
            print(f"[{self.session_id}] Error sending result: Connection closed.")
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {e}"); await self.websocket.close(1011,
                                                                                                "Failed to send result")


# Renamed Handler Function for clarity
async def handle_command_streaming_connection(websocket, config, active_listeners_dict):
    session_id = f"{websocket.remote_address}"
    session = None
    try:
        session = CommandStreamingSession(websocket, config, session_id)  # Use simplified session class

        if not await session.initialize_model():
            print(f"[{session_id}] Model initialization failed. Aborting session.")
            return

        active_listeners_dict[websocket] = session
        print(f"Command streaming session started for {session_id}. Total sessions: {len(active_listeners_dict)}")

        # Send acknowledgment (Always "listening_for_command" now)
        await websocket.send(json.dumps({"status": "listening_for_command"}))
        print(f"[{session_id}] Sent acknowledgment: listening_for_command")

        # Main loop to receive audio chunks
        async for message in websocket:
            if isinstance(message, bytes):
                await session.process_audio_chunk(message)
            elif isinstance(message, str):
                print(f"[{session_id}] Received text message during stream: {message[:100]}")
                if message.strip().lower() == 'stop_stream':
                    print(f"[{session_id}] Received 'stop_stream'. Terminating.");
                    await session.send_result(status="terminated", command="Client stop", time_val=0);
                    break
            else:
                print(f"[{session_id}] Warning: Received non-bytes/non-str message: {type(message)}")

        print(f"[{session_id}] Audio receiving loop finished.")

    # Exception Handling (Unchanged from previous version, robust)
    except websockets.exceptions.ConnectionClosedOK:
        print(f"[{session_id}] Client closed connection cleanly.")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"[{session_id}] Client connection closed error: Code={e.code}")
    except asyncio.CancelledError:
        print(f"[{session_id}] Handler task cancelled."); raise
    except Exception as e:
        print(f"[{session_id}] Unexpected error in handler: {type(e).__name__} - {e}")
        import traceback;
        traceback.print_exc()
        if websocket.open: await websocket.close(code=1011, reason=f"Handler error: {e}")
    finally:
        # Cleanup Session (Unchanged, uses session variable which is CommandStreamingSession now)
        print(f"Cleaning up session for {session_id}")
        if session and session.processing_task and not session.processing_task.done():
            session.processing_task.cancel()
            print(f"[{session_id}] Cancelled processing task.")
            try:
                await asyncio.wait_for(session.processing_task, timeout=0.5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
            except Exception as e:
                print(f"Error awaiting task cancel: {e}")
        removed = active_listeners_dict.pop(websocket, None)
        if removed:
            print(f"Removed session {session_id}. Remaining: {len(active_listeners_dict)}")
        else:
            print(f"[{session_id}] Warning: Session not found in dict during cleanup.")
        if websocket.open: await websocket.close(code=1001, reason="Session ended")
        print(f"[{session_id}] Cleanup complete.")
