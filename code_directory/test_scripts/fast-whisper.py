from faster_whisper import WhisperModel

# Tiny model terrible with far and more quiet voice
# Small performs ok, some mistakes though
# Medium performs quite well, but takes significantly longer to process
# Large-v3 performs even better, but takes even more time to process

model_size = "tiny"

# Run on CPU with INT8, float32 also possible
model = WhisperModel(model_size, device="cpu", compute_type="int8")

segments, info = model.transcribe("data/stt-test-files/test30.wav", beam_size=5)

print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
