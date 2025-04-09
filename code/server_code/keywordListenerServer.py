# keyword_listener_server.py
import asyncio
import json
import numpy as np
import websockets
import traceback
import time  # For monotonic time checks if needed

from faster_whisper import WhisperModel

# --- State & Config ---
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1
SAMPLE_RATE = 16000  # Assume client sends at this rate


# --- Keyword Listener Session Class ---
class KeywordListenerSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id  # Unique ID for logging
        self.audio_buffer = np.array([], dtype=np.float32)
        self.command_text_buffer = ""
        self.last_speech_time_in_buffer = 0.0
        self.current_state = STATE_WAITING_FOR_KEYWORD
        self.is_processing = False  # Lock
        self.processing_task = None
        self.model = None  # Will be loaded
        self.vad_params = {
            'threshold': config.get('vad_threshold', 0.5),
            'min_silence_duration_ms': config.get('min_silence_ms', 500)
        }
        self.buffer_threshold_frames = int(config.get('buffer_size_s', 3.0) * SAMPLE_RATE)
        self.activation_keyword_lower = config['activation_keyword'].lower().strip()
        self.termination_keyword_lower = config['termination_keyword'].lower().strip()
        self.command_end_silence_s = config['command_end_silence_s']

        print(f"[{self.session_id}] Session created. Config: {config}")

    async def initialize_model(self):
        """Loads the required Whisper model for the session."""
        model_name = self.config.get("stt_model", "base")  # Default to small/fast model?
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        if not self.model:
            await self.send_error("Failed to load STT model on server.")
            return False
        return True

    async def process_audio_chunk(self, chunk):
        """Appends audio chunk and triggers processing."""
        if not isinstance(chunk, bytes):
            print(f"[{self.session_id}] Error: Received non-bytes audio chunk.")
            return

        try:
            # Assuming chunk is raw float32 data
            new_audio = np.frombuffer(chunk, dtype=np.float32)
            self.audio_buffer = np.concatenate((self.audio_buffer, new_audio))
        except Exception as e:
            print(f"[{self.session_id}] Error converting audio chunk: {e}")
            await self.send_error(f"Server error processing audio: {e}")
            return

        should_transcribe = False
        if self.current_state == STATE_CAPTURING_COMMAND and len(self.audio_buffer) > SAMPLE_RATE * 0.3:
            should_transcribe = True
        elif self.current_state == STATE_WAITING_FOR_KEYWORD and len(self.audio_buffer) >= self.buffer_threshold_frames:
            should_transcribe = True

        if should_transcribe and not self.is_processing:
            self.is_processing = True
            # Use ensure_future or create_task - ensure_future is often simpler
            self.processing_task = asyncio.ensure_future(self._run_transcription_logic())
            # Optional: Add callback to handle task completion/errors
            # self.processing_task.add_done_callback(self._processing_task_done)

    # def _processing_task_done(self, task):
    #     """Callback when transcription task finishes (optional)."""
    #     self.is_processing = False # Always release lock
    #     try:
    #         task.result() # Raise exception if task failed
    #         print(f"[{self.session_id}] Processing task finished successfully.")
    #     except asyncio.CancelledError:
    #          print(f"[{self.session_id}] Processing task cancelled.")
    #     except Exception as e:
    #         print(f"[{self.session_id}] Processing task failed: {e}")
    #         # Decide if session should be terminated on processing error
    #         # asyncio.ensure_future(self.send_error(f"Transcription error: {e}"))

    async def _run_transcription_logic(self):
        """Core transcription and state logic."""
        if not self.model:
            await self.send_error("STT Model not available.")
            self.is_processing = False
            return  # Should not happen if initialize_model worked

        buffer_to_process = self.audio_buffer.copy()
        clear_main_buffer_after = (self.current_state == STATE_WAITING_FOR_KEYWORD)

        print(
            f"[{self.session_id}] Processing buffer ({len(buffer_to_process) / SAMPLE_RATE:.1f}s)... State: {self.current_state}")
        try:
            processing_start_time = time.monotonic()  # For timing if needed

            segments, info = self.model.transcribe(
                buffer_to_process,
                beam_size=5,
                vad_filter=True,
                vad_parameters=self.vad_params
            )

            # --- Process Segments (Identical logic to previous version) ---
            speech_detected_in_this_pass = False
            activation_keyword_found_in_this_pass = False
            last_segment_end_time = 0.0  # Track end time within this pass

            for i, segment in enumerate(segments):
                segment_text = segment.text.strip()
                print(segment_text)
                if not segment_text: continue

                speech_detected_in_this_pass = True
                segment_text_lower = segment_text.lower().replace(',', '').replace('.', '')
                last_segment_end_time = segment.end  # Keep track of latest end time

                # State: Waiting
                if self.current_state == STATE_WAITING_FOR_KEYWORD:
                    if self.termination_keyword_lower in segment_text_lower:
                        print(f"[{self.session_id}] Termination keyword detected.")
                        await self.send_result(None)  # Send None for termination
                        return  # Stop processing

                    if self.activation_keyword_lower in segment_text_lower:
                        print(f"[{self.session_id}] Activation keyword detected.")
                        self.current_state = STATE_CAPTURING_COMMAND
                        activation_keyword_found_in_this_pass = True
                        keyword_index = segment_text_lower.find(self.activation_keyword_lower)
                        start_command_index = keyword_index + len(self.activation_keyword_lower)
                        command_part = segment_text[start_command_index:].strip()
                        self.command_text_buffer = command_part if command_part else ""
                        print(f"[{self.session_id}] Command buffer started: '{self.command_text_buffer}'")
                        self.last_speech_time_in_buffer = last_segment_end_time  # Update main tracker

                # State: Capturing
                elif self.current_state == STATE_CAPTURING_COMMAND:
                    print(f"[{self.session_id}] Appending command segment: \"{segment_text}\"")
                    self.command_text_buffer += " " + segment_text
                    self.command_text_buffer = self.command_text_buffer.strip()
                    self.last_speech_time_in_buffer = last_segment_end_time  # Update main tracker

            # --- Post-Segment Logic ---
            if self.current_state == STATE_CAPTURING_COMMAND:
                processed_duration_s = info.duration
                # Use the updated self.last_speech_time_in_buffer which reflects the latest segment end time
                silence_duration_at_end = processed_duration_s - self.last_speech_time_in_buffer

                print(
                    f"[{self.session_id}] Silence check: Last speech @ {self.last_speech_time_in_buffer:.2f}s, Processed: {processed_duration_s:.2f}s, Silence: {silence_duration_at_end:.2f}s")

                # Only end command if speech WAS detected in this pass, preventing silence-only buffers from ending capture prematurely.
                if speech_detected_in_this_pass and silence_duration_at_end >= self.command_end_silence_s:
                    final_command = self.command_text_buffer.strip()
                    print(f"[{self.session_id}] End of command detected. Final: \"{final_command}\"")
                    await self.send_result(final_command)
                    return  # Stop processing
                else:
                    print(f"[{self.session_id}] Continuing command capture...")
                    clear_main_buffer_after = False  # Ensure buffer is NOT cleared

            # --- Buffer Management ---
            if clear_main_buffer_after:
                print(f"[{self.session_id}] Clearing buffer after waiting.")
                self.audio_buffer = np.array([], dtype=np.float32)
                self.command_text_buffer = ""
                self.last_speech_time_in_buffer = 0.0
            # If capturing, buffer remains uncleared

        except asyncio.CancelledError:
            print(f"[{self.session_id}] Transcription task cancelled.")
            raise  # Re-raise CancelledError if needed
        except Exception as e:
            print(f"[{self.session_id}] Error during transcription logic: {e}")
            print(traceback.format_exc())
            await self.send_error(f"Transcription error: {e}")
            # Consider closing connection here?
            # await self.websocket.close(code=1011, reason="Transcription processing error")

        finally:
            self.is_processing = False  # Release lock

    async def send_result(self, command):
        """Sends the final result JSON to the client and closes."""
        result_data = {
            "status": "result" if command is not None else "terminated",
            "command": command
        }
        try:
            await self.websocket.send(json.dumps(result_data))
            print(f"[{self.session_id}] Sent final result: {result_data}")
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {e}")
        # No finally block for close here - let the main handler manage session lifetime


async def send_error(self, message):
    """Sends an error message JSON to the client."""
    if self.websocket.open:
        error_data = {"status": "error", "message": message}
        try:
            await self.websocket.send(json.dumps(error_data))
            print(f"[{self.session_id}] Sent error: {message}")
        except Exception as e:
            print(f"[{self.session_id}] Error sending error message: {e}")
        # Don't close connection here - let main handler decide


# --- Main Handler Function (to be called by server.py) ---
async def handle_keyword_listener_connection(websocket, config, active_listeners_dict):
    """Manages a single client's keyword listening session."""
    session_id = f"{websocket.remote_address}"  # Simple ID
    session = KeywordListenerSession(websocket, config, session_id)

    # Initialize model before adding to active listeners
    if not await session.initialize_model():
        # Error should have been sent by initialize_model
        # No need to add to dict, just return
        if websocket.open:
            await websocket.close(1011, "Model initialization failed")
        return

    active_listeners_dict[websocket] = session
    print(f"Listener session started for {session_id}. Total sessions: {len(active_listeners_dict)}")

    try:
        # Send acknowledgment
        await websocket.send(json.dumps({"status": "listening"}))

        # Receive audio stream
        async for message in websocket:
            if isinstance(message, bytes):
                await session.process_audio_chunk(message)
            else:
                print(f"[{session_id}] Warning: Received non-bytes message during stream: {message[:100]}")
                # Handle potential text commands like 'stop' if desired

        # If loop finishes, client disconnected before result/termination
        print(f"[{session_id}] Client disconnected before session completion.")

    except websockets.exceptions.ConnectionClosedOK:
        print(f"[{session_id}] ConnectionClosedOK received.")
    except websockets.exceptions.ConnectionClosedError as e:
        print(f"[{session_id}] ConnectionClosedError: {e}")
    except asyncio.CancelledError:
        print(f"[{session_id}] Listener handler task cancelled.")
        # Ensure websocket is closed if cancelled externally
        if websocket.open: await websocket.close(1001, "Handler cancelled")
    except Exception as e:
        print(f"[{session_id}] Unexpected error in listener handler: {e}")
        print(traceback.format_exc())
        if websocket.open:
            await session.send_error(f"Unexpected server error: {e}")
            await websocket.close(1011, "Unexpected server error")
    finally:
        # --- Cleanup Session ---
        print(f"Cleaning up listener session for {session_id}")
        # Cancel any ongoing processing task
        if session.processing_task and not session.processing_task.done():
            session.processing_task.cancel()
            print(f"[{session_id}] Cancelled ongoing processing task during cleanup.")
        # Remove from active listeners dict
        removed_session = active_listeners_dict.pop(websocket, None)
        if removed_session:
            print(f"Removed listener session {session_id}. Remaining sessions: {len(active_listeners_dict)}")
        else:
            print(f"Warning: Session {session_id} not found in active dictionary during cleanup.")
        # Ensure connection is closed if not already
        if websocket.open:
            await websocket.close(code=1001, reason="Session ended")
