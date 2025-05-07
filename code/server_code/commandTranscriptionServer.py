import asyncio
import json
import time
import numpy as np
from faster_whisper import WhisperModel
import websockets

SAMPLE_RATE = 16000  # Should match client

class CommandStreamingSession:
    def __init__(self, websocket, config, session_id):
        self.websocket = websocket
        self.config = config
        self.session_id = session_id

        # Buffer for ongoing, chunked transcription (sliding window)
        self.audio_buffer = np.array([], dtype=np.float32)
        # Buffer to store ALL audio for the current command, for the final pass
        self.full_command_audio_buffer = np.array([], dtype=np.float32)

        self.command_text_buffer = "" # Holds incrementally built text, mostly for prompting
        self.last_segment_text = ""   # Used for initial_prompt in chunked transcription

        self.is_processing = False
        self.processing_task = None
        self.session_ended = False
        self.speech_has_started = False
        self.last_speech_detected_time = None
        self.model_interim = None
        self.model_final = None
        self.stt_model_interim_name = "tiny.en" # Default to a small model
        self.stt_model_final_name = config.get("stt_model", "distil-large-v3") # Your current accurate model

        self.vad_params = {
            'threshold': config.get('vad_threshold', 0.5),
            'min_silence_duration_ms': config.get('min_silence_ms', 250) # smaller for faster VAD in Whisper
        }

        # Interim transcription chunk size (how much audio to feed Whisper in each sliding window pass)
        self.interim_transcribe_chunk_seconds = 0.5
        # Overlap for interim transcription
        self.interim_overlap_seconds = 0

        if self.interim_overlap_seconds >= self.interim_transcribe_chunk_seconds:
            print(f"[{self.session_id}] Warning: Overlap >= interim chunk size. Reducing overlap.")
            self.interim_overlap_seconds = self.interim_transcribe_chunk_seconds / 2.5
        
        self.interim_whisper_chunk_frames = int(self.interim_transcribe_chunk_seconds * SAMPLE_RATE)
        self.interim_overlap_frames = int(self.interim_overlap_seconds * SAMPLE_RATE)

        # Minimum audio length to attempt any processing
        self.min_process_frames = int(0.5 * SAMPLE_RATE)
        if self.interim_whisper_chunk_frames < self.min_process_frames:
            self.interim_whisper_chunk_frames = self.min_process_frames


        # End-of-Command Silence
        self.command_end_silence_s = config.get('command_end_silence_s', 1.5)

        print(
            f"[{self.session_id}] Command Streaming Session created. "
            f"End Silence: {self.command_end_silence_s}s, "
            f"VAD Thresh: {self.vad_params['threshold']}, VAD Min Silence: {self.vad_params['min_silence_duration_ms']}ms, "
            f"STT Model: {config.get('stt_model')}, "
            f"Interim Whisper Chunk: {self.interim_transcribe_chunk_seconds:.1f}s ({self.interim_whisper_chunk_frames} frames), "
            f"Interim Overlap: {self.interim_overlap_seconds:.1f}s ({self.interim_overlap_frames} frames)"
        )

    async def initialize_models(self):
        model_name_interim = self.stt_model_interim_name
        print(f"[{self.session_id}] Loading INTERIM Whisper model: {model_name_interim} (Device: cuda, Compute: float16)")
        self.model_interim = WhisperModel(model_name_interim, device="cuda", compute_type="float16")
        print(f"[{self.session_id}] Interim Whisper model loaded successfully.")

        model_name_final = self.stt_model_final_name
        if model_name_interim == model_name_final:
            print(f"[{self.session_id}] Final model is the same as interim. Reusing loaded model.")
            self.model_final = self.model_interim
        else:
            print(f"[{self.session_id}] Loading FINAL Whisper model: {model_name_final} (Device: cuda, Compute: float16)")
            self.model_final = WhisperModel(model_name_final, device="cuda", compute_type="float16")
            print(f"[{self.session_id}] Final Whisper model loaded successfully.")

    async def process_audio_chunk(self, chunk_bytes):
        if self.session_ended: return
        new_audio = np.frombuffer(chunk_bytes, dtype=np.float32)
        if new_audio.size == 0: return

        self.audio_buffer = np.concatenate((self.audio_buffer, new_audio))
        self.full_command_audio_buffer = np.concatenate((self.full_command_audio_buffer, new_audio))

        # We need enough audio in the self.audio_buffer to extract a full interim_whisper_chunk_frames
        should_transcribe_interim = (len(self.audio_buffer) >= self.interim_whisper_chunk_frames)

        if should_transcribe_interim and not self.is_processing:
            if self.processing_task and not self.processing_task.done():
                print(f"[{self.session_id}] Warning: Transcription already in progress."); return
            self.is_processing = True
            # Run _run_interim_transcription_logic for chunked processing
            self.processing_task = asyncio.create_task(self._run_interim_transcription_logic())
            try:
                await asyncio.wait_for(self.processing_task, timeout=None) # Let it run
            except Exception as task_err:
                print(f"[{self.session_id}] Error occurred in interim processing task: {task_err}")
            finally:
                if not self.session_ended: self.is_processing = False

    async def _run_interim_transcription_logic(self):
        if self.session_ended: return

        # Take the LATEST audio data amounting to interim_whisper_chunk_frames for transcription
        buffer_to_process = self.audio_buffer[-self.interim_whisper_chunk_frames:].copy()
        frames_in_this_pass = len(buffer_to_process)

        if frames_in_this_pass < self.min_process_frames:
            print(f"[{self.session_id}] Interim buffer too short ({frames_in_this_pass / SAMPLE_RATE:.2f}s). Skipping pass."); return

        print(f"[{self.session_id}] Starting interim transcription on latest audio segment ({frames_in_this_pass / SAMPLE_RATE:.1f}s)...")
        transcription_start_time = time.time()

        try:
            # Use self.last_segment_text as prompt for better continuity in interim results
            segments_generator, info = self.model_interim.transcribe(
                buffer_to_process,
                beam_size=5, # Smaller beam for interim might be faster if needed
                vad_filter=True,
                vad_parameters=self.vad_params
            )
            # duration_processed = info.duration # This is duration of buffer_to_process
            # print(f"[{self.session_id}] Whisper Info (Interim): Processed Duration={duration_processed:.2f}s, Language={info.language}")

            current_pass_text_parts = []
            speech_detected_in_this_pass = False
            last_segment_in_pass_obj = None
            
            segments_list = list(segments_generator)

            for segment in segments_list:
                if self.session_ended: return
                segment_text = segment.text.strip()
                # print(f"[{self.session_id}] Interim Segment: \"{segment_text}\" [{segment.start:.2f}s -> {segment.end:.2f}s]")
                if not segment_text: continue
                speech_detected_in_this_pass = True
                current_pass_text_parts.append(segment_text)
                last_segment_in_pass_obj = segment
            
            transcription_end_time = time.time()
            # print(f"[{self.session_id}] Interim transcription pass took {transcription_end_time - transcription_start_time:.2f}s")

            if current_pass_text_parts:
                # This text is mainly to update self.last_segment_text for the next prompt
                text_from_this_pass = " ".join(current_pass_text_parts)
                # We don't build the main command_text_buffer here anymore,
                # as the final pass will generate the full text.
                # self.command_text_buffer = ... (no longer needed to be built this way)
                # print(f"[{self.session_id}] Interim text: \"{text_from_this_pass}\"") # For debugging

            if last_segment_in_pass_obj and last_segment_in_pass_obj.text.strip():
                # Update prompt for next interim pass
                words_for_prompt = last_segment_in_pass_obj.text.strip().split()
                self.last_segment_text = " ".join(words_for_prompt[-15:]) # Prompt with last 15 words
            elif not speech_detected_in_this_pass:
                 # If no speech in this interim pass, and we haven't started speech yet for the command, clear prompt.
                 if not self.speech_has_started: # Or if self.full_command_audio_buffer is small
                    self.last_segment_text = ""


            # --- Silence Accumulation Logic (triggers final transcription) ---
            if speech_detected_in_this_pass:
                self.speech_has_started = True
                self.last_speech_detected_time = time.monotonic()
                # print(f"[{self.session_id}] Speech detected in interim pass. Resetting silence timer.")
            else: # No speech in this interim pass
                if self.speech_has_started and self.last_speech_detected_time is not None:
                    current_silence_duration = time.monotonic() - self.last_speech_detected_time
                    print(f"[{self.session_id}] No speech in interim pass. Accumulated silence: {current_silence_duration:.2f}s (Threshold: {self.command_end_silence_s}s)")
                    if current_silence_duration >= self.command_end_silence_s:
                        if self.full_command_audio_buffer.size > self.min_process_frames: # Ensure there's something to transcribe
                            print(f"[{self.session_id}] End of command detected by silence. Triggering FINAL transcription.")
                            final_command_text = await self._run_final_transcription()
                            await self.send_result(status="result", command=final_command_text, time_val=current_silence_duration)
                        else:
                            print(f"[{self.session_id}] Silence detected, but full audio buffer too short. Terminating.")
                            await self.send_result(status="terminated", command=None, time_val=0)
                        return # Important: exit after sending result
                # else:
                    # print(f"[{self.session_id}] No speech in interim pass, silence detection not active or speech not started.")
            # --- End Silence Logic ---

            # --- Interim Audio Buffer Management (Sliding Window) ---
            # Amount of effectively new audio processed in this interim pass's window
            newly_processed_frames_interim = self.interim_whisper_chunk_frames - self.interim_overlap_frames
            frames_to_trim_interim = max(0, newly_processed_frames_interim)

            if len(self.audio_buffer) >= frames_to_trim_interim:
                self.audio_buffer = self.audio_buffer[frames_to_trim_interim:]
            else:
                # This case should ideally not happen if logic is correct
                # print(f"[{self.session_id}] Warning: Interim buffer trimming inconsistency. Clearing interim buffer.")
                self.audio_buffer = np.array([], dtype=np.float32)
            
            # Max buffer check for self.audio_buffer (interim buffer)
            # Should be large enough to hold a couple of interim chunks
            max_interim_buffer_frames = self.interim_whisper_chunk_frames * 2
            if len(self.audio_buffer) > max_interim_buffer_frames:
                # print(f"[{self.session_id}] Warning: Interim audio_buffer exceeds max size. Trimming oldest.")
                self.audio_buffer = self.audio_buffer[-max_interim_buffer_frames:]

        except Exception as e:
            print(f"[{self.session_id}] Error during interim transcription logic: {type(e).__name__} - {e}")
            # Potentially send an error message or clean up
            # await self.send_result(status="error", command=f"Error: {e}", time_val=0)


    async def _run_final_transcription(self):
        if self.session_ended: return "" # Should not happen if called correctly
        if self.full_command_audio_buffer.size < self.min_process_frames:
            print(f"[{self.session_id}] Full command audio buffer too short for final transcription. Skipping.")
            return ""

        print(f"[{self.session_id}] Starting FINAL transcription on full command audio ({len(self.full_command_audio_buffer) / SAMPLE_RATE:.1f}s)...")
        final_transcription_start_time = time.time()
        
        # For final pass, we usually want highest quality. Beam size can be larger.
        # No initial_prompt needed as we transcribe the whole thing.
        # VAD filter can be applied, but be mindful it doesn't chop off desired parts.
        final_segments_generator, final_info = self.model_final.transcribe(
            self.full_command_audio_buffer,
            beam_size=5, # Default or slightly larger
            vad_filter=True, # Apply VAD to clean up final output
            vad_parameters={'min_silence_duration_ms': 500} # Standard VAD for final pass
        )
        
        final_text_parts = []
        for segment in final_segments_generator:
            final_text_parts.append(segment.text.strip())
        
        final_command = " ".join(final_text_parts).strip()
        
        final_transcription_end_time = time.time()
        print(f"[{self.session_id}] FINAL transcription pass took {final_transcription_end_time - final_transcription_start_time:.2f}s")
        print(f"[{self.session_id}] Final command: \"{final_command}\" (Language: {final_info.language}, Duration: {final_info.duration:.2f}s)")
        
        return final_command

    async def send_result(self, status, command, time_val):
        if self.session_ended:
            print(f"[{self.session_id}] send_result called but session already ended."); return
        
        print(f"[{self.session_id}] Marking session as ended and preparing to send result.")
        self.session_ended = True # Set ended flag early
        self.is_processing = False # Stop any ongoing interim processing

        # Cancel any pending processing task if it exists and is not done
        if self.processing_task and not self.processing_task.done():
            print(f"[{self.session_id}] Cancelling active processing task before sending result.")
            self.processing_task.cancel()
            try:
                await asyncio.wait_for(self.processing_task, timeout=0.5) # Give it a moment to cancel
            except asyncio.TimeoutError:
                print(f"[{self.session_id}] Timeout waiting for processing task to cancel.")
            except asyncio.CancelledError:
                print(f"[{self.session_id}] Processing task successfully cancelled.")
            except Exception as e:
                print(f"[{self.session_id}] Error while cancelling processing task: {e}")
        
        self.processing_task = None


        if not self.websocket:
            print(f"[{self.session_id}] Cannot send result, websocket is closed or None."); return

        result_data = {"status": status, "command": command, "time": time_val+1}
        try:
            print(f"[{self.session_id}] Sending final result: {result_data}")
            await self.websocket.send(json.dumps(result_data))
            print(f"[{self.session_id}] Sent final result successfully.")
        except websockets.exceptions.ConnectionClosed:
            print(f"[{self.session_id}] Error sending result: Connection was already closed.")
        except Exception as e:
            print(f"[{self.session_id}] Error sending result: {type(e).__name__} - {e}")
        finally:
            if self.websocket:
                print(f"[{self.session_id}] Closing websocket from server side.")
                await self.websocket.close(code=1000, reason=f"Result sent: {status}")
            print(f"[{self.session_id}] Websocket interaction finished for send_result.")
            # Further cleanup of buffers can happen here or in a dedicated cleanup method
            self.audio_buffer = np.array([], dtype=np.float32)
            self.full_command_audio_buffer = np.array([], dtype=np.float32)
            self.last_segment_text = ""
            self.command_text_buffer = "" # Not really used for final result anymore


# ... (handle_command_streaming_connection remains largely the same) ...
# Ensure the handler properly awaits session.initialize_models()
# and cleans up the session.
# The finally block in handle_command_streaming_connection already tries to cancel processing_task.
# Make sure config parameters like 'buffer_size_s' and 'overlap_s' are passed from client.

# Handler function
async def handle_command_streaming_connection(websocket, config, active_listeners_dict):
    session_id = f"{websocket.remote_address}"
    session = None
    try:
        session = CommandStreamingSession(websocket, config, session_id)
        await session.initialize_models()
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
