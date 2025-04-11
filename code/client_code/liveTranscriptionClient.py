import queue
import sys
import sounddevice as sd
import numpy as np
import time
import threading
from faster_whisper import WhisperModel

# --- States ---
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1

# --- Configuration & Globals ---
SAMPLE_RATE = 16000
command_detection_time = 0

audio_queue = queue.Queue()
result_queue = queue.Queue(maxsize=1)


# This is called (from a separate thread) for each audio block.
def audio_callback(indata, frames, time, status):
    global audio_queue
    if status:
        print(status, file=sys.stderr)
    mono_data = indata.flatten()
    try:
        audio_queue.put_nowait(mono_data.copy())
    except queue.Full:
        pass


# Processes audio, detects activation/termination keywords, captures command after activation.
def transcribe_worker(model, buffer_threshold_frames, activation_keyword, termination_keyword,
                      command_end_silence_s, vad_params, is_running_flag, current_state):
    global audio_queue, result_queue, command_detection_time
    command_detection_time = 0
    print("Transcription worker started.")
    audio_buffer = np.array([], dtype=np.float32)
    command_text_buffer = ""  # Buffer for command text after activation keyword
    last_speech_time_in_buffer = 0.0  # Tracks end time of speech in current buffer

    activation_keyword_lower = activation_keyword.lower().strip()
    termination_command_lower = termination_keyword.lower().strip()

    while is_running_flag[0]:
        try:
            try:
                # If capturing command, block longer to ensure we get data
                timeout = 1.0 if current_state[0] == STATE_CAPTURING_COMMAND else 0.2
                audio_chunk = audio_queue.get(block=True, timeout=timeout)
                audio_buffer = np.concatenate((audio_buffer, audio_chunk), axis=0)
            except queue.Empty:
                if current_state[0] == STATE_CAPTURING_COMMAND:
                    if len(audio_buffer) < SAMPLE_RATE * 0.2:
                        continue
                    else:
                        print("Audio queue empty while capturing, checking buffer for silence...")
                        pass
                else:
                    continue

            # Decide whether to transcribe
            should_transcribe = False
            # Always transcribe if capturing and have some audio
            if current_state[0] == STATE_CAPTURING_COMMAND and len(audio_buffer) > SAMPLE_RATE * 0.3:
                should_transcribe = True
            # Transcribe if waiting and buffer is full
            elif current_state[0] == STATE_WAITING_FOR_KEYWORD and len(audio_buffer) >= buffer_threshold_frames:
                should_transcribe = True

            if should_transcribe:
                processing_start_time = time.time()

                # Transcribe the current buffer
                segments, info = model.transcribe(
                    audio_buffer,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=vad_params
                )

                processing_end_time = time.time()
                print(f"Buffer processed in {processing_end_time - processing_start_time:.2f}s.")

                # Process Segments
                speech_detected_in_this_pass = False
                current_segment_texts = []
                keyword_found_in_this_pass = False

                for i, segment in enumerate(segments):
                    segment_text = segment.text.strip()
                    if not segment_text: continue  # Skip empty segments

                    current_segment_texts.append(segment_text)
                    speech_detected_in_this_pass = True
                    segment_text_lower = segment_text.lower().replace(',', '').replace('.', '')
                    last_speech_time_in_buffer = segment.end

                    # State: Waiting for Keyword
                    if current_state[0] == STATE_WAITING_FOR_KEYWORD:
                        # Check for Termination Keyword first
                        if termination_command_lower in segment_text_lower:
                            print(f"\nTermination keyword '{termination_keyword}' detected in: \"{segment_text}\"")
                            result_queue.put_nowait(None)
                            is_running_flag[0] = False
                            return

                        # Check for Activation Keyword
                        if activation_keyword_lower in segment_text_lower:
                            print(f"\nActivation keyword '{activation_keyword}' detected in: \"{segment_text}\"")
                            current_state[0] = STATE_CAPTURING_COMMAND
                            keyword_found_in_this_pass = True

                            # Extract text after the keyword in this specific segment
                            keyword_index = segment_text_lower.find(activation_keyword_lower)
                            command_part = segment_text[keyword_index:].strip()
                            if command_part:
                                print(f"Command started with: \"{command_part}\"")
                                command_text_buffer = command_part  # Start the command buffer
                            else:
                                print("Listening for command...")
                                command_text_buffer = ""  # Ensure buffer is empty if nothing follows keyword


                    # State: Capturing Command
                    elif current_state[0] == STATE_CAPTURING_COMMAND:
                        # If activation was found earlier in this pass, or not at all this pass, append
                        if not keyword_found_in_this_pass or i > segments.index(segment):
                            print(f"Current captured command: \"{segment_text}\"")
                            command_text_buffer = segment_text
                            command_text_buffer = command_text_buffer.strip()

                # Post-Segment Processing Logic

                clear_buffer_now = False
                # State: Capturing Command - Check for Silence
                if current_state[0] == STATE_CAPTURING_COMMAND:
                    processed_duration_s = info.duration  # Duration of audio Whisper actually processed
                    silence_duration_at_end = processed_duration_s - last_speech_time_in_buffer

                    if silence_duration_at_end < 0.2:
                        command_detection_time = time.time()
                    elif silence_duration_at_end > 0.2 and command_detection_time == 0:
                        command_detection_time = time.time()

                    # If enough silence is detected after the last speech in the processed chunk
                    if speech_detected_in_this_pass and silence_duration_at_end >= command_end_silence_s:
                        print("-" * 28)
                        print(f"End of command detected ({silence_duration_at_end:.2f}s silence).")
                        final_command = command_text_buffer
                        if not final_command:
                            print("Warning: Command ended but no text captured after keyword.")
                            final_command = ""

                        print(f"Final Command: \"{final_command}\"")
                        print("-" * 28)

                        result_queue.put_nowait((final_command, command_detection_time))
                        is_running_flag[0] = False
                        break

                    else:
                        # Not enough silence / still potentially speaking
                        print(f"  Continuing command capture (Silence: {silence_duration_at_end:.2f}s "
                              f"< {command_end_silence_s:.2f}s)")
                        # DO NOT CLEAR BUFFER while capturing command
                        clear_buffer_now = False

                # State: Waiting for Keyword - Buffer Management
                elif current_state[0] == STATE_WAITING_FOR_KEYWORD:
                    # If we were waiting and didn't find any keyword, clear the buffer
                    # to avoid processing old audio repeatedly.
                    clear_buffer_now = True

                # Clear Buffer, if needed
                if clear_buffer_now:
                    audio_buffer = np.array([], dtype=np.float32)
                    command_text_buffer = ""
                    last_speech_time_in_buffer = 0.0

        except Exception as e:
            print(f"\nError in transcription worker")
            is_running_flag[0] = False
            try:
                result_queue.put_nowait(Exception(f"Worker error: {e}"))
            except queue.Full:
                pass
            break

    print("Transcription worker finished.")


# Listens for an activation keyword, captures subsequent command until silence,
# or stops immediately on a termination keyword.
def listen_for_keyword(model_name, activation_keyword, termination_keyword, command_end_silence_s, device_id,
                       compute_type, buffer_size_s, vad_threshold, min_silence_ms, device_type=None,
                       blocksize=int(SAMPLE_RATE * 0.5)):
    global audio_queue, result_queue
    audio_queue = queue.Queue()
    result_queue = queue.Queue(maxsize=1)

    is_running_flag = [True]
    current_state = [STATE_WAITING_FOR_KEYWORD]

    stream = None
    transcription_thread = None

    try:
        print(f"Loading model '{model_name}' ({device_type}/{compute_type})...")
        model = WhisperModel(model_name, device=device_type, compute_type=compute_type)
        print("Model loaded.")

        buffer_threshold_frames = int(buffer_size_s * SAMPLE_RATE)
        vad_params = dict(
            threshold=vad_threshold,
            min_silence_duration_ms=min_silence_ms
        )

        print(f"Listening for activation keyword: '{activation_keyword}'")
        print(f"Listening for termination keyword: '{termination_keyword}'")

        # Start transcription worker thread
        transcription_thread = threading.Thread(
            target=transcribe_worker,
            args=(
                model, buffer_threshold_frames, activation_keyword, termination_keyword,
                command_end_silence_s, vad_params, is_running_flag, current_state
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
        print("\nStream active. Listening... (Ctrl+C to stop)")

        # Wait for the result from the worker thread
        final_result = result_queue.get(block=True)

        result_received_time = time.time()

        # Handle result
        if isinstance(final_result, Exception):
            print(f"Worker thread error: {final_result}")
            return final_result
        elif final_result is None:
            print("Termination keyword detected.")
            return None
        else:
            final_command, command_detection_time = final_result
            print("Activation keyword and command captured.")

            # Calculate the duration
            silence_to_return_duration = result_received_time - command_detection_time

            # Return the command and the duration
            return final_command, silence_to_return_duration

    except KeyboardInterrupt:
        print("\nStopping via KeyboardInterrupt...")
        is_running_flag[0] = False
        try:
            result_queue.put_nowait("KeyboardInterrupt")
        except queue.Full:
            pass
        return "KeyboardInterrupt"

    except Exception as e:
        print(f"\n--- Error in listen_for_keyword_command function ---")
        is_running_flag[0] = False
        try:
            result_queue.put_nowait(e)
        except queue.Full:
            pass
        return e

    finally:
        # Cleanup
        print("Cleaning up resources...")
        if stream is not None:
            if stream.active:
                print("Stopping audio stream...")
                stream.stop()
            stream.close()  # Close it regardless of active state if it exists

        is_running_flag[0] = False  # Ensure flag is False for worker

        if transcription_thread is not None and transcription_thread.is_alive():
            print("Waiting for transcription worker to finish...")
            transcription_thread.join(timeout=2.0)

        # Empty queues
        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break
        while not result_queue.empty():
            try:
                result_queue.get_nowait()
            except queue.Empty:
                break

        print("Listener finished.")
