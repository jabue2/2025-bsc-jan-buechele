import argparse
import queue
import sys
import sounddevice as sd
import numpy as np
import time
import threading
from faster_whisper import WhisperModel
import os
import traceback  # For detailed error logging

# --- States ---
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1

# --- Configuration & Globals ---
SAMPLE_RATE = 16000
DEFAULT_ACTIVATION_KEYWORD = "hey raspberry pi" # Keyword to start command capture
DEFAULT_TERMINATION_KEYWORD = "goodbye raspberry pi" # Keyword to stop immediately
DEFAULT_COMMAND_END_SILENCE_S = 1.5 # Seconds of silence to end command capture

audio_queue = queue.Queue()
result_queue = queue.Queue(maxsize=1)

# --- Audio Callback ---
def audio_callback(indata, frames, time, status):
    """This is called (from a separate thread) for each audio block."""
    global audio_queue
    if status:
        print(status, file=sys.stderr)
    mono_data = indata.flatten()
    try:
        audio_queue.put_nowait(mono_data.copy())
    except queue.Full:
        # Dropping frames is usually better than blocking the audio thread
        # print("Warning: Audio queue full, dropping frame.", file=sys.stderr)
        pass

# --- Transcription Thread Worker ---
def transcribe_worker(
    model,
    buffer_threshold_frames,
    keyword,
    bye_command,
    command_end_silence_s,
    buffer_size_s,
    vad_params,
    is_running_flag,
    current_state # Pass mutable state list
):
    """
    Processes audio, detects activation/termination keywords, captures command after activation.
    """
    global audio_queue, result_queue, final_command1
    print("Transcription worker started.")
    audio_buffer = np.array([], dtype=np.float32)
    command_text_buffer = "" # Buffer for command text after activation keyword
    last_speech_time_in_buffer = 0.0 # Tracks end time of speech in current buffer

    keyword_lower = keyword.lower().strip()
    bye_command_lower = bye_command.lower().strip()

    while is_running_flag[0]:
        try:
            # Get audio data
            try:
                # If capturing command, block longer to ensure we get data
                timeout = 1.0 if current_state[0] == STATE_CAPTURING_COMMAND else 0.2
                audio_chunk = audio_queue.get(block=True, timeout=timeout)
                audio_buffer = np.concatenate((audio_buffer, audio_chunk), axis=0)
            except queue.Empty:
                # --- Handle timeout when queue is empty ---
                if current_state[0] == STATE_CAPTURING_COMMAND:
                    # If we were capturing and the queue becomes empty for a while,
                    # it might indicate the end of speech. Process the current buffer
                    # one last time to check for silence duration.
                    # Check if buffer has *anything* to process.
                     if len(audio_buffer) < SAMPLE_RATE * 0.2: # Need some audio to check silence
                         continue # Not enough data, wait longer
                     else:
                         print("Audio queue empty while capturing, checking buffer for silence...")
                         # Proceed to transcription logic below to check silence
                         pass # Let the existing transcription logic handle it
                else:
                    # Waiting for keyword, queue empty is normal, just loop
                    continue

            # --- Decide whether to transcribe ---
            should_transcribe = False
            # Always transcribe if capturing and have some audio
            if current_state[0] == STATE_CAPTURING_COMMAND and len(audio_buffer) > SAMPLE_RATE * 0.3:
                 should_transcribe = True
            # Transcribe if waiting and buffer is full
            elif current_state[0] == STATE_WAITING_FOR_KEYWORD and len(audio_buffer) >= buffer_threshold_frames:
                 should_transcribe = True

            if should_transcribe:
                # print(f"\nProcessing buffer ({len(audio_buffer) / SAMPLE_RATE:.1f}s)... State: {current_state[0]}") # Debug
                processing_start_time = time.perf_counter()

                # Transcribe the current buffer
                segments, info = model.transcribe(
                    audio_buffer,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=vad_params
                )

                processing_end_time = time.perf_counter()
                # print(f"Buffer processed in {processing_end_time - processing_start_time:.2f}s. Lang: {info.language} ({info.language_probability:.2f})") # Debug

                # --- Process Segments ---
                speech_detected_in_this_pass = False
                current_segment_texts = [] # For debug/logging
                keyword_found_in_this_pass = False

                for i, segment in enumerate(segments):
                    segment_text = segment.text.strip()
                    if not segment_text: continue # Skip empty segments

                    current_segment_texts.append(segment_text)
                    speech_detected_in_this_pass = True
                    segment_text_lower = segment_text.lower().replace(',', '').replace('.', '')
                    last_speech_time_in_buffer = segment.end # Update with the latest speech end time in buffer

                    # --- State: Waiting for Keyword ---
                    if current_state[0] == STATE_WAITING_FOR_KEYWORD:
                        # Check for Termination Keyword first
                        if bye_command_lower in segment_text_lower:
                            print(f"\nTermination keyword '{bye_command}' detected in: \"{segment_text}\"")
                            result_queue.put_nowait(None) # Signal termination
                            is_running_flag[0] = False
                            return # Exit worker function immediately

                        # Check for Activation Keyword
                        if keyword_lower in segment_text_lower:
                            print(f"\nActivation keyword '{keyword}' detected in: \"{segment_text}\"")
                            current_state[0] = STATE_CAPTURING_COMMAND
                            keyword_found_in_this_pass = True # Mark detection in this pass

                            # Extract text *after* the keyword in this specific segment
                            keyword_index = segment_text_lower.find(keyword_lower)
                            start_command_index = keyword_index + len(keyword_lower)
                            command_part = segment_text[start_command_index:].strip()
                            if command_part:
                                print(f"Command started with: \"{command_part}\"")
                                command_text_buffer = command_part # Start the command buffer
                            else:
                                print("Listening for command...")
                                command_text_buffer = "" # Ensure buffer is empty if nothing follows keyword

                            # Don't break segment loop - command might continue in next segment of same buffer

                    # --- State: Capturing Command ---
                    # This check ensures we append segments that come *after* the one containing the keyword,
                    # or the rest of the segment *containing* the keyword if processing continues.
                    elif current_state[0] == STATE_CAPTURING_COMMAND:
                         # If activation was found *earlier* in this pass, or not at all this pass, append
                         if not keyword_found_in_this_pass or i > segments.index(
                                segment):
                              print(f"Appending command segment: \"{segment_text}\"")
                              command_text_buffer += " " + segment_text
                              command_text_buffer = command_text_buffer.strip()
                              final_command1 = segment_text
                         # If activation was found in *this segment* (and we didn't add the partial text above),
                         # we need to potentially add subsequent text if transcription split it oddly.
                         # This case is less common with good VAD but handled implicitly by processing
                         # segments sequentially. The 'command_part' logic above handles the initial bit.

                # --- Post-Segment Processing Logic ---

                clear_buffer_now = False
                # --- State: Capturing Command - Check for Silence ---
                if current_state[0] == STATE_CAPTURING_COMMAND:
                    buffer_duration_s = len(audio_buffer) / SAMPLE_RATE
                    processed_duration_s = info.duration # Duration of audio Whisper actually processed
                    silence_duration_at_end = processed_duration_s - last_speech_time_in_buffer

                    # Debug print for silence check
                    # print(f"  Capturing State: Last speech end in buffer: {last_speech_time_in_buffer:.2f}s "
                    #       f"(Processed duration: {processed_duration_s:.2f}s)")
                    # print(f"  Calculated silence at end: {silence_duration_at_end:.2f}s "
                    #       f"(Threshold: {command_end_silence_s}s)")

                    # Check if silence duration threshold is met
                    # Also consider if no speech was detected *at all* in this pass while capturing
                    # (could happen if only silence was in the buffer chunk)
                    # We add a check `speech_detected_in_this_pass` to avoid ending prematurely
                    # if the buffer just filled with silence but speech happened right before.
                    # A robust check needs `last_speech_time_in_buffer` relative to the *overall stream time*,
                    # which is complex. Relying on silence within the buffer is more practical here.

                    # If enough silence is detected *after* the last speech in the processed chunk
                    if speech_detected_in_this_pass and silence_duration_at_end >= command_end_silence_s:
                        print("-" * 20)
                        print(f"End of command detected ({silence_duration_at_end:.2f}s silence).")
                        final_command = final_command1.strip()
                        if not final_command:
                            print("Warning: Command ended but no text captured after keyword.")
                            final_command = "" # Return empty string? Or maybe re-arm? Let's return empty.

                        print(f"Final Command: \"{final_command}\"")
                        print("-" * 20)

                        result_queue.put_nowait(final_command) # Send final command
                        is_running_flag[0] = False
                        break # Exit worker loop

                    elif not speech_detected_in_this_pass and len(command_text_buffer) > 0 and \
                         (time.monotonic() - processing_start_time) > command_end_silence_s + buffer_size_s:
                         # Alternative check: If capturing, have *some* command, but haven't seen speech
                         # recently (approximated by processing time + buffer), maybe end command? Less reliable.
                         # Let's stick to the primary silence detection based on VAD results for now.
                         pass

                    else:
                        # Not enough silence / still potentially speaking
                        print(f"  Continuing command capture (Silence: {silence_duration_at_end:.2f}s < {command_end_silence_s:.2f}s)")
                        # *** DO NOT CLEAR BUFFER *** while capturing command
                        clear_buffer_now = False

                # --- State: Waiting for Keyword - Buffer Management ---
                elif current_state[0] == STATE_WAITING_FOR_KEYWORD:
                     # If we were waiting and didn't find any keyword, clear the buffer
                     # to avoid processing old audio repeatedly.
                     clear_buffer_now = True

                # --- Clear Buffer If Needed ---
                if clear_buffer_now:
                     # print("Clearing audio buffer.") # Debug
                     audio_buffer = np.array([], dtype=np.float32)
                     command_text_buffer = "" # Reset command buffer too
                     last_speech_time_in_buffer = 0.0 # Reset silence tracking


        except Exception as e:
            print(f"\n--- Error in transcription worker ---", file=sys.stderr)
            print(traceback.format_exc(), file=sys.stderr)
            is_running_flag[0] = False
            try:
                result_queue.put_nowait(Exception(f"Worker error: {e}"))
            except queue.Full:
                 pass
            break # Exit loop on error

    print("Transcription worker finished.")


# --- Main Listening Function ---
def listen_for_keyword(
    model_name="small.en",
    # language="en", # Add back if needed
    keyword=DEFAULT_ACTIVATION_KEYWORD,
    bye_command=DEFAULT_TERMINATION_KEYWORD,
    command_end_silence_s=DEFAULT_COMMAND_END_SILENCE_S,
    device_id=None,
    device_type="cpu",
    compute_type="int8",
    blocksize=int(SAMPLE_RATE * 0.5),
    buffer_size_s=3.0, # Buffer size before transcribing (when waiting)
    vad_threshold=0.5,
    min_silence_ms=500 # VAD param, helps segment speech
):
    """
    Listens for an activation keyword, captures subsequent command until silence,
    or stops immediately on a termination keyword.

    Args:
        model_name (str): Name of the Faster Whisper model.
        # language (str): Language code (e.g., 'en'). If None, uses auto-detect.
        keyword (str): The keyword phrase to start command capture.
        bye_command (str): The command phrase to stop listening and return None.
        command_end_silence_s (float): Seconds of silence after speech to end command capture.
        device_id (int/str, optional): Input device ID or substring. Defaults to None (system default).
        device_type (str): 'cpu' or 'cuda'.
        compute_type (str): 'int8', 'float16', 'float32'.
        blocksize (int): Audio block size in frames.
        buffer_size_s (float): Size of internal buffer before transcription attempt (when waiting).
        vad_threshold (float): VAD confidence threshold.
        min_silence_ms (int): VAD minimum silence duration for splitting segments.

    Returns:
        str: The transcribed command text after the activation keyword.
             Returns empty string "" if command ends immediately after keyword with no text.
        None: If the termination_keyword is detected.
        Exception: If an error occurred during processing.
        str: "KeyboardInterrupt" if stopped manually.
    """
    global audio_queue, result_queue
    audio_queue = queue.Queue()
    result_queue = queue.Queue(maxsize=1)

    is_running_flag = [True]
    current_state = [STATE_WAITING_FOR_KEYWORD] # Use mutable list for state

    stream = None
    transcription_thread = None
    final_result = None

    try:
        print(f"Loading model '{model_name}' ({device_type}/{compute_type})...")
        model = WhisperModel(model_name, device=device_type, compute_type=compute_type)
        print("Model loaded.")

        buffer_threshold_frames = int(buffer_size_s * SAMPLE_RATE)
        vad_params = dict(
            threshold=vad_threshold,
            min_silence_duration_ms=min_silence_ms
        )

        print(f"Listening for activation keyword: '{keyword}'")
        print(f"Listening for termination keyword: '{bye_command}'")
        # print(f"Using language: {language if language else 'Auto Detect'}") # Add back if needed
        print(f"Command end silence: {command_end_silence_s}s")
        print(f"VAD silence threshold: {min_silence_ms}ms")

        # Start transcription worker thread
        transcription_thread = threading.Thread(
            target=transcribe_worker,
            args=(
                model, buffer_threshold_frames, keyword, bye_command,
                command_end_silence_s, buffer_size_s, vad_params, is_running_flag, current_state
            ),
            daemon=True
        )
        transcription_thread.start()

        # Start audio stream
        print(f"Attempting audio stream (Device: {device_id if device_id is not None else 'Default'})...")
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=blocksize,
            device=device_id,
            channels=1,
            dtype='float32',
            callback=audio_callback
        )
        stream.start()
        print("\n--- Stream active. Listening... (Ctrl+C to stop) ---")

        # Wait for the result from the worker thread
        final_result = result_queue.get(block=True) # Wait indefinitely

        # --- Handle result ---
        if isinstance(final_result, Exception):
            print(f"Worker thread error: {final_result}", file=sys.stderr)
            return final_result # Propagate the error
        elif final_result is None:
            print("Termination keyword detected.")
            return None
        else:
            print("Activation keyword and command captured.")
            return final_result # This is the captured command string

    except KeyboardInterrupt:
        print("\nStopping via KeyboardInterrupt...")
        is_running_flag[0] = False
        try: result_queue.put_nowait("KeyboardInterrupt") # Unblock getter if waiting
        except queue.Full: pass
        return "KeyboardInterrupt"

    except Exception as e:
        print(f"\n--- Error in listen_for_keyword_command function ---", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        is_running_flag[0] = False
        try: result_queue.put_nowait(e) # Unblock getter if waiting
        except queue.Full: pass
        return e

    finally:
        # --- Cleanup ---
        print("Cleaning up resources...")
        if stream is not None: # Check if stream was successfully created
            if stream.active:
                print("Stopping audio stream...")
                stream.stop()
            stream.close() # Close it regardless of active state if it exists

        is_running_flag[0] = False # Ensure flag is False for worker

        if transcription_thread is not None and transcription_thread.is_alive():
            print("Waiting for transcription worker to finish...")
            transcription_thread.join(timeout=2.0)
            if transcription_thread.is_alive():
                 print("Warning: Transcription thread did not exit cleanly.", file=sys.stderr)

        # Drain queues
        while not audio_queue.empty():
            try: audio_queue.get_nowait()
            except queue.Empty: break
        while not result_queue.empty():
            try: result_queue.get_nowait()
            except queue.Empty: break

        print("Listener finished.")

