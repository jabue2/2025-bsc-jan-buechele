import argparse
import queue
import sys
import sounddevice as sd
import numpy as np
import time
import threading
from faster_whisper import WhisperModel
import soundfile as sf
import os
import traceback  # For detailed error logging

# Needed for import of functions from pipelineCodePi.py
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pipelineCodeLaptop import llm, kokoro

# --- States ---
STATE_WAITING_FOR_KEYWORD = 0
STATE_CAPTURING_COMMAND = 1

# --- Configuration & Globals ---
audio_queue = queue.Queue()
is_running = True
is_processing_command = False
SAMPLE_RATE = 16000  # Whisper optimal rate
KEYWORD = "hey raspberry pi"
COMMAND_END_SILENCE_DURATION_S = 1.5  # Seconds of silence to consider command finished

# --- Argument Parsing ---
# (Keep your existing argument parsing)
# ... (parser setup as before) ...
parser = argparse.ArgumentParser(description="Live transcription using Faster Whisper with command capture.")
parser.add_argument("--model", default="base.en",
                    help="Faster Whisper model size (e.g., tiny.en, base.en, small.en, medium.en, large-v3)")
parser.add_argument("--language", default="en", type=str,
                    help="Language code (e.g., 'en', 'de') for transcription. MUST be set for reliable keyword matching (None may detect differently each time).")
parser.add_argument("--device_type", default="cpu", help="Device to use for computation ('cpu', 'cuda')")
parser.add_argument("--compute_type", default="int8", help="Type of computation ('int8', 'float16', 'float32')")
parser.add_argument("--device", type=int, default=None,
                    help="Input device ID (integer) or substring of device name (string).")
parser.add_argument("--blocksize", type=int, default=int(SAMPLE_RATE * 0.5),
                    help=f"Audio block size in frames (default: {int(SAMPLE_RATE * 0.5)} frames = 0.5 seconds)")  # 0.5 sec block size
parser.add_argument("--buffer_size_s", type=float, default=4.0,
                    help="Size of audio buffer in seconds before transcription attempt (adjust as needed)")  # Might need slightly larger buffer
parser.add_argument("--list_devices", action="store_true", help="List available audio devices and exit")
# Ensure VAD is used by default for this logic, or add --use_vad flag if preferred control
parser.add_argument("--vad_threshold", type=float, default=0.5,
                    help="VAD confidence threshold (0-1). Higher = stricter.")
parser.add_argument("--min_silence_ms", type=int, default=1000,
                    help="Minimum silence duration (ms) for VAD to potentially split segments.")

args = parser.parse_args()

# Force English if keyword is English and language is None
if args.language is None and "hey raspberry pi" in KEYWORD:
    print("Warning: Setting language to 'en' for reliable keyword matching.")
    args.language = 'en'
elif args.language is None:
    print("Warning: Language detection is enabled. Keyword matching might be unreliable if language fluctuates.")

# --- Device Listing ---
if args.list_devices:
    # ... (same as before) ...
    print("Available audio devices:")
    try:
        print(sd.query_devices())
    except Exception as e:
        print(f"Could not query devices: {e}")
    sys.exit(0)


# --- Audio Callback ---
def audio_callback(indata, frames, time, status):
    """This is called (from a separate thread) for each audio block."""
    if status:
        print(status, file=sys.stderr)  # Report errors from the stream
    # Add audio data to the queue as a NumPy array copy
    # Ensure mono
    mono_data = indata.flatten()  # Flatten in case it's (N, 1)
    audio_queue.put(mono_data.copy())


# --- Transcription Thread ---
def transcribe_worker(model, buffer_threshold_frames):
    print("Transcription worker started.")
    global is_processing_command
    audio_buffer = np.array([], dtype=np.float32)
    current_state = STATE_WAITING_FOR_KEYWORD
    command_text_buffer = ""
    last_speech_time_in_buffer = 0.0  # Tracks the end time of the last speech segment within the current buffer

    while is_running:
        try:
            # Wait for audio data for a short period
            if is_processing_command:
                time.sleep(0.1)  # Wait actively without consuming CPU heavily
                continue  # Skip the rest of the loop until flag is False
            try:
                audio_chunk = audio_queue.get(block=True, timeout=0.2)  # Shorter timeout to be more responsive
            except queue.Empty:
                # Check for command end timeout even if queue is empty
                if current_state == STATE_CAPTURING_COMMAND:
                    # Estimate silence based on time since last detected speech in buffer
                    # This requires knowing the 'current time' relative to the buffer, which is tricky.
                    # A simpler check: if queue is empty for a while, maybe command ended? Less reliable.
                    # Let's rely on processing the buffer and checking silence at the *end* of it.
                    pass  # Continue loop to check buffer or wait for more data
                else:
                    continue  # Go back to waiting for data

            audio_buffer = np.concatenate((audio_buffer, audio_chunk), axis=0)

            # --- Decide whether to transcribe ---
            # Transcribe if buffer is full OR if we are capturing and have *some* audio
            # Avoid transcribing tiny chunks constantly if waiting for keyword.
            should_transcribe = False
            if current_state == STATE_WAITING_FOR_KEYWORD and len(audio_buffer) >= buffer_threshold_frames:
                should_transcribe = True
                # print(f"\nBuffer full ({len(audio_buffer)/SAMPLE_RATE:.1f}s), transcribing for keyword...")
            elif current_state == STATE_CAPTURING_COMMAND and len(
                    audio_buffer) > SAMPLE_RATE * 0.5:  # Transcribe more readily when capturing
                should_transcribe = True
                # print(f"\nCapturing command, buffer ({len(audio_buffer)/SAMPLE_RATE:.1f}s), transcribing...")

            if should_transcribe:
                print(f"\nProcessing buffer ({len(audio_buffer) / SAMPLE_RATE:.1f}s)...")
                processing_start_time = time.perf_counter()

                # Prepare VAD parameters - essential for detecting speech end
                vad_params = dict(
                    threshold=args.vad_threshold,
                    min_silence_duration_ms=args.min_silence_ms  # Use arg for silence duration
                )

                # Transcribe the current buffer
                # Using VAD is important here to get accurate segment end times
                segments, info = model.transcribe(
                    audio_buffer,
                    beam_size=5,
                    language=args.language,
                    vad_filter=True,
                    vad_parameters=vad_params
                )

                # Track if any speech was detected in this buffer chunk
                speech_detected_in_this_pass = False
                current_segment_text = ""

                # --- Process Segments ---
                keyword_found_in_this_pass = False
                for i, segment in enumerate(segments):
                    segment_text = segment.text.strip()
                    current_segment_text += segment_text + " "  # Aggregate text for logging
                    speech_detected_in_this_pass = True  # If we process any segment, speech was detected
                    last_speech_time_in_buffer = segment.end  # Update end time of last speech

                    # State: Waiting for Keyword
                    if current_state == STATE_WAITING_FOR_KEYWORD:
                        if KEYWORD in segment_text.lower().replace(',', ''):
                            print(f"Keyword '{KEYWORD}' detected in segment: \"{segment_text}\"")
                            keyword_found_in_this_pass = True
                            current_state = STATE_CAPTURING_COMMAND

                            # Extract text *after* the keyword in this segment
                            keyword_index = segment_text.lower().find(KEYWORD.lower())
                            start_command_index = keyword_index + len(KEYWORD)
                            command_text_buffer = segment_text[start_command_index:].strip()  # Start command buffer
                            if command_text_buffer:
                                print(f"Command started with: \"{command_text_buffer}\"")
                            else:
                                print("Listening for command...")
                            # No break here, continue processing segments in this buffer in case command follows immediately

                    # State: Capturing Command
                    elif current_state == STATE_CAPTURING_COMMAND:
                        # Append text if it's not the segment where the keyword was just found
                        # (to avoid duplicating the partial text from that segment)
                        if not keyword_found_in_this_pass or i > segments.index(
                                segment):  # Simple way to check if segment is after keyword segment
                            print(f"Appending command segment: \"{segment_text}\"")
                            command_text_buffer += " " + segment_text
                            command_text_buffer = command_text_buffer.strip()  # Keep it clean

                processing_end_time = time.perf_counter()
                print(
                    f"Buffer processed in {processing_end_time - processing_start_time:.2f}s. Detected language: {info.language} ({info.language_probability:.2f})")
                if current_segment_text: print(f"Transcription for this pass: \"{current_segment_text.strip()}\"")

                # --- Check for End of Command ---
                clear_buffer_now = False
                if current_state == STATE_CAPTURING_COMMAND:
                    buffer_duration_s = len(audio_buffer) / SAMPLE_RATE
                    # Check silence at the end of the *processed* part of the buffer
                    silence_duration_at_end = info.duration - last_speech_time_in_buffer

                    # We need to consider if the buffer *ends* with silence
                    # If speech was detected recently, don't end command yet
                    # If no speech was detected *at all* in this pass (maybe buffer filled with silence),
                    # rely on the silence duration calculation.

                    print(
                        f"  State: Capturing. Last speech ended at: {last_speech_time_in_buffer:.2f}s in buffer (Buffer duration: {buffer_duration_s:.2f}s, Processed duration by Whisper: {info.duration:.2f}s)")
                    print(f"  Calculated silence at end of processed audio: {silence_duration_at_end:.2f}s")

                    # If the detected silence at the end of processed speech is long enough...
                    if silence_duration_at_end >= COMMAND_END_SILENCE_DURATION_S:
                        print("-" * 20)
                        print(f"End of command detected ({silence_duration_at_end:.2f}s silence).")
                        final_command = current_segment_text.strip()
                        print(f"Final Command: \"{final_command}\"")
                        print("-" * 20)

                        # --- PROCESS THE FINAL COMMAND HERE ---
                        # e.g., call another function: process_user_command(final_command)
                        is_processing_command = True
                        llmResponse = llm("llama3.1:8b", final_command)
                        audioFile = kokoro('b', "af_heart", llmResponse)
                        # Read the audio file into a NumPy array and get the sample rate
                        data, fs = sf.read(audioFile, dtype='float32')  # Read as float32, common for sounddevice
                        print(f"Read audio: {len(data)} samples, Sample rate: {fs} Hz")

                        # Play the audio data
                        sd.play(data, fs)

                        # Wait for playback to finish (important!)
                        sd.wait()

                        print("Playback finished.")
                        print("Clearing audio queue...")
                        drained_items = 0
                        while not audio_queue.empty():
                            try:
                                audio_queue.get_nowait()
                                drained_items += 1
                            except queue.Empty:
                                break
                        print(f"Drained {drained_items} items from queue.")

                        # **** Unset flag to RESUME processing incoming audio ****
                        is_processing_command = False
                        # --------------------------------------

                        # Reset state and buffers
                        current_state = STATE_WAITING_FOR_KEYWORD
                        command_text_buffer = ""
                        last_speech_time_in_buffer = 0.0
                        clear_buffer_now = True  # Clear buffer after command processing
                    else:
                        # Not enough silence yet, keep capturing
                        print(f"  Continuing to capture command (Silence threshold: {COMMAND_END_SILENCE_DURATION_S}s)")
                        # Don't clear the buffer, we need the history for the next transcription pass
                        clear_buffer_now = False

                # --- Buffer Management ---
                if current_state == STATE_WAITING_FOR_KEYWORD:
                    # If we were waiting and didn't find the keyword, clear the buffer
                    clear_buffer_now = True

                if clear_buffer_now:
                    print("Clearing audio buffer.")
                    audio_buffer = np.array([], dtype=np.float32)
                    last_speech_time_in_buffer = 0.0  # Reset this too when buffer clears
                # else: If capturing, buffer keeps growing until command ends


        except queue.Empty:
            # This was handled earlier in the loop
            continue
        except Exception as e:
            print(f"\n--- Error in transcription worker ---", file=sys.stderr)
            print(traceback.format_exc(), file=sys.stderr)
            print(f"Error: {e}", file=sys.stderr)
            print("------------------------------------", file=sys.stderr)
            # Attempt to recover: Reset state and clear buffer
            current_state = STATE_WAITING_FOR_KEYWORD
            audio_buffer = np.array([], dtype=np.float32)
            command_text_buffer = ""
            last_speech_time_in_buffer = 0.0
            time.sleep(1)  # Avoid spamming errors

    print("Transcription worker finished.")


# --- Main Function ---
def main():
    global is_running
    # Add check for language argument
    if args.language is None:
        print("\n*********************************************************************")
        print("WARNING: --language is not set. Keyword matching may be unreliable.")
        print("         Consider setting '--language en' (or your target language).")
        print("*********************************************************************\n")
        time.sleep(2)  # Give user time to see warning

    try:
        print("Loading model...")
        model = WhisperModel(args.model, device=args.device_type, compute_type=args.compute_type)
        print(f"Model '{args.model}' loaded ({args.device_type}/{args.compute_type}).")

        buffer_threshold_frames = int(args.buffer_size_s * SAMPLE_RATE)
        print(f"Keyword: '{KEYWORD}'")
        print(f"Buffer size: {args.buffer_size_s}s ({buffer_threshold_frames} frames)")
        print(f"Audio block size: {args.blocksize} frames ({(args.blocksize / SAMPLE_RATE):.2f}s)")
        print(f"VAD min silence: {args.min_silence_ms}ms")
        print(f"Command end silence: {COMMAND_END_SILENCE_DURATION_S}s")
        if args.language: print(f"Target language: {args.language}")

        # Start transcription worker thread
        transcription_thread = threading.Thread(target=transcribe_worker, args=(model, buffer_threshold_frames),
                                                daemon=True)
        transcription_thread.start()

        # Start audio stream
        print(
            f"Attempting to open audio stream with device='{args.device}', samplerate={SAMPLE_RATE}, blocksize={args.blocksize}...")
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=args.blocksize,
            device=args.device,  # None uses default device
            channels=1,  # Mono input
            dtype='float32',
            callback=audio_callback
        )
        with stream:
            print("\n--- Stream active. Listening... Press Ctrl+C to stop. ---")
            # Keep main thread alive while background threads do work
            while is_running and transcription_thread.is_alive():
                time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\n--- Error in main function ---", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        print(f"Error: {e}", file=sys.stderr)
        print("------------------------------", file=sys.stderr)
        # Use parser.exit for standard argument/runtime errors if possible
        # msg = getattr(e, 'message', str(e)) # This might not exist on all exceptions
        # parser.exit(type(e).__name__ + ': ' + str(e))

    finally:
        is_running = False  # Signal worker thread to stop
        if 'transcription_thread' in locals() and transcription_thread.is_alive():
            print("Waiting for transcription worker to finish...")
            transcription_thread.join(timeout=2.0)  # Wait briefly
        print("Exiting.")


if __name__ == "__main__":
    main()
