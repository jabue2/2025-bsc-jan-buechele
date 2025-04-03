import argparse
import queue
import sys
import sounddevice as sd
import numpy as np
import time
import threading

# Make sure faster_whisper is installed: pip install faster-whisper
# Make sure sounddevice is installed: pip install sounddevice
try:
    from faster_whisper import WhisperModel
except ImportError:
    print("Error: faster_whisper not found. Please install it: pip install faster-whisper")
    sys.exit(1)

# --- Configuration & Globals ---
audio_queue = queue.Queue()
is_running = True
SAMPLE_RATE = 16000 # Whisper optimal rate

# --- Argument Parsing ---
def int_or_str(text):
    """Helper function for argparse to accept either integer or string."""
    try:
        return int(text)
    except ValueError:
        return text

parser = argparse.ArgumentParser(description="Live transcription using Faster Whisper.")
parser.add_argument("--model", default="base.en", help="Faster Whisper model size (e.g., tiny.en, base.en, small.en, medium.en, large-v3)")
parser.add_argument("--language", default=None, type=str, help="Language code (e.g., 'en', 'de') for transcription. If None, detects automatically.")
parser.add_argument("--device_type", default="cpu", help="Device to use for computation ('cpu', 'cuda')")
parser.add_argument("--compute_type", default="int8", help="Type of computation ('int8', 'float16', 'float32')")
parser.add_argument("--device", type=int_or_str, default=None, help="Input device ID (integer) or substring of device name (string).")
parser.add_argument("--blocksize", type=int, default=int(SAMPLE_RATE * 0.5), help=f"Audio block size in frames (default: {int(SAMPLE_RATE * 0.5)} frames = 0.5 seconds)") # 0.5 sec block size
parser.add_argument("--buffer_size_s", type=float, default=5.0, help="Size of audio buffer in seconds before transcription attempt")
parser.add_argument("--list_devices", action="store_true", help="List available audio devices and exit")
parser.add_argument("--use_vad", action="store_true", help="Use Silero VAD to filter out silence")
parser.add_argument("--vad_threshold", type=float, default=0.5, help="VAD confidence threshold (0-1). Higher = stricter.")

args = parser.parse_args()

# --- Device Listing ---
if args.list_devices:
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
        print(status, file=sys.stderr) # Report errors from the stream
    # Add audio data to the queue as a NumPy array copy
    audio_queue.put(indata.copy())

# --- Transcription Thread ---
def transcribe_worker(model, buffer_threshold_frames):
    print("Transcription worker started.")
    audio_buffer = np.array([], dtype=np.float32)

    while is_running:
        try:
            # Wait for audio data for a short period
            audio_chunk = audio_queue.get(block=True, timeout=0.5) # Timeout allows checking is_running flag
            audio_buffer = np.concatenate((audio_buffer, audio_chunk[:, 0]), axis=0) # Assume mono, take first channel if stereo

            # Check if buffer is full enough
            if len(audio_buffer) >= buffer_threshold_frames:
                print(f"\nBuffer full ({len(audio_buffer)/SAMPLE_RATE:.1f}s), transcribing...")
                processing_start_time = time.perf_counter()

                # Prepare VAD parameters if VAD is enabled
                vad_params = None
                if args.use_vad:
                    vad_params = dict(
                        threshold=args.vad_threshold,  # Use the argument
                        min_silence_duration_ms=500  # Keep or adjust this too
                        # Other possible params: min_speech_duration_ms=250, speech_pad_ms=400
                    )

                # Transcribe
                segments, info = model.transcribe(
                    audio_buffer,
                    beam_size=5,
                    language=args.language, # None for auto-detect
                    vad_filter=args.use_vad, # Enable VAD filter if requested
                    vad_parameters=vad_params
                 )

                print(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")

                full_text = ""
                for segment in segments:
                    segment_text = segment.text.strip()
                    full_text += segment_text + " "
                    # Print segments immediately for lower perceived latency
                    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment_text}")

                processing_end_time = time.perf_counter()
                print(f"Transcription took: {processing_end_time - processing_start_time:.2f}s")
                print("-" * 10)
                # print(f"Full text for buffer: {full_text.strip()}") # Optional: print full text

                # Clear the buffer after processing
                audio_buffer = np.array([], dtype=np.float32)

        except queue.Empty:
            # Queue was empty, just loop again to check is_running
            continue
        except Exception as e:
            print(f"Error in transcription worker: {e}", file=sys.stderr)
            # Clear buffer on error?
            audio_buffer = np.array([], dtype=np.float32)
            time.sleep(1) # Avoid spamming errors

    print("Transcription worker finished.")


# --- Main Function ---
def main():
    global is_running
    try:
        print("Loading model...")
        model = WhisperModel(args.model, device=args.device_type, compute_type=args.compute_type)
        print(f"Model '{args.model}' loaded ({args.device_type}/{args.compute_type}).")

        buffer_threshold_frames = int(args.buffer_size_s * SAMPLE_RATE)
        print(f"Buffer size: {args.buffer_size_s}s ({buffer_threshold_frames} frames)")
        print(f"Audio block size: {args.blocksize} frames ({(args.blocksize/SAMPLE_RATE):.2f}s)")
        if args.language: print(f"Target language: {args.language}")
        if args.use_vad: print("Using VAD filter.")

        # Start transcription worker thread
        transcription_thread = threading.Thread(target=transcribe_worker, args=(model, buffer_threshold_frames), daemon=True)
        transcription_thread.start()

        # Start audio stream
        print(f"Attempting to open audio stream with device='{args.device}', samplerate={SAMPLE_RATE}, blocksize={args.blocksize}...")
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=args.blocksize,
            device=args.device, # None uses default device
            channels=1,         # Mono input
            dtype='float32',    # FasterWhisper expects float32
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
        parser.exit(type(e).__name__ + ': ' + str(e))
    finally:
        is_running = False # Signal worker thread to stop
        if 'transcription_thread' in locals() and transcription_thread.is_alive():
             print("Waiting for transcription worker to finish...")
             transcription_thread.join(timeout=2.0) # Wait briefly
        print("Exiting.")

if __name__ == "__main__":
    main()