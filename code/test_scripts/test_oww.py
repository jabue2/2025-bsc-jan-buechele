import sys

import sounddevice as sd
import numpy as np
import time
from openwakeword.model import Model as WakewordModel
import argparse

# --- Configuration ---
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms chunk size recommended for OWW
# Allow selecting keyword via command line for easier testing
parser = argparse.ArgumentParser()
parser.add_argument("--keyword", default="alexa", help="Pre-trained keyword to detect (e.g., alexa, hey_mycroft)")
parser.add_argument("--threshold", type=float, default=0.5, help="Detection threshold (0.0 to 1.0)")
parser.add_argument("--device", type=int, default=None, help="Input device ID (optional)")
args = parser.parse_args()

KEYWORD = args.keyword
THRESHOLD = args.threshold
DEVICE_ID = args.device
# --- End Configuration ---

print(f"Attempting to load pre-trained OWW model: '{KEYWORD}'")
try:
    # Load by name
    oww_model = WakewordModel(wakeword_models=["/Users/janbuechele/2025-bsc-jan-buechele/data/wakeword_models/hey_toy.onnx"], inference_framework='onnx')
    print(f"Model '{KEYWORD}' loaded successfully.")
except Exception as e:
    print(f"Error loading OWW model '{KEYWORD}': {e}")
    exit()

# Shared variable to store the latest prediction score for the target keyword
latest_score = 0.0

def audio_callback(indata, frames, time, status):
    """This function is called by sounddevice for each audio chunk."""
    global latest_score
    if status:
        print(status, file=sys.stderr)

    try:
        # Ensure correct dtype
        audio_chunk = indata.astype(np.float32) # Input should already be float32 if dtype='float32' requested

        # Perform prediction
        prediction = oww_model.predict(audio_chunk)

        # Update score if keyword is present
        if KEYWORD in prediction:
            latest_score = prediction[KEYWORD]
        else:
            # This case shouldn't happen if the model only loaded the specific keyword,
            # but good practice to handle it.
            latest_score = 0.0
            # print(f"DEBUG: Prediction keys {list(prediction.keys())} don't include {KEYWORD}")

    except Exception as e:
        print(f"Error during prediction callback: {e}", file=sys.stderr)
        latest_score = 0.0 # Reset on error

print(f"\nStarting audio stream...")
print(f"Configuration: Sample Rate={SAMPLE_RATE}, Chunk Size={CHUNK_SAMPLES}, Device={DEVICE_ID if DEVICE_ID is not None else 'Default'}")
print(f"Listening for '{KEYWORD}' with threshold {THRESHOLD}...")
print("(Press Ctrl+C to stop)")

try:
    # Use sounddevice's InputStream context manager
    with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=CHUNK_SAMPLES,
            device=DEVICE_ID,
            channels=1,
            dtype='float32',
            callback=audio_callback):

        # Check actual sample rate used by the stream
        # Note: Getting stream attributes directly is cleaner if needed later
        # For now, just query the device default as a hint
        try:
            dev_info = sd.query_devices(DEVICE_ID, 'input')
            print(f"DEBUG: Default Sample Rate for selected device: {dev_info['default_samplerate']} Hz (Stream will use {SAMPLE_RATE} Hz)")
        except Exception as e:
             print(f"DEBUG: Could not query device info: {e}")


        # Main loop to print scores without blocking the callback
        while True:
            score = latest_score # Read the latest score from the shared variable
            if score > 0.01: # Only print if score is non-negligible
                detection_marker = "<<< DETECTION!" if score > THRESHOLD else ""
                print(f"\rScore: {score:.4f} {detection_marker}        ", end='') # Use \r to update in place

            # Prevent busy-waiting
            time.sleep(0.05) # Update display roughly 20 times/sec

except KeyboardInterrupt:
    print("\nStopping.")
except Exception as e:
    print(f"\nAn error occurred: {e}")

print("Stream closed.")