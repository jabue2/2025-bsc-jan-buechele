from faster_whisper import WhisperModel
from ollama import chat
from ollama import ChatResponse
import os
import time
from pydub import AudioSegment

start = time.time()

# tiny, base, small, medium or large-v3
whisperModelSize = "base"
# gemmar3:1b, qwen2.5:1.5b, qwen2.5:0.5b, deepseek-r1:1.5b
llmModel = "gemma3:1b"
# low, medium, high, also different voices available
piperModel = 'data/tts-models/en_US-lessac-medium.onnx'

# Run on CPU with INT8, float32 also possible
sttModel = WhisperModel(whisperModelSize, device="cpu", compute_type="int8")

audio = AudioSegment.from_wav("data/stt-test-files/prompt2.wav")
audio = audio.set_channels(1).set_frame_rate(16000)
audio.export("data/stt-test-files/prompt2processed.wav", format="wav")

segments, info = sttModel.transcribe("data/stt-test-files/prompt2processed.wav", beam_size=5)

print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

fullTranscription = ""

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
    fullTranscription += segment.text

end = time.time()
lengthSTT = end - start
start = time.time()

# Give context to model, about how it should answer
context = ("Generate an answer that is suitable and understandable for a child. You are a smart toy,"
           "so your answer should not be too long. Be precise and concise. Also the answer will be read"
           "out, so do NOT use symbols that can't be read, like emojis, faces or any other stuff of that sort."
           "The prompt is the following:"
           "")

fullMessage = context + fullTranscription

# Get response from LLM
response: ChatResponse = chat(model=llmModel, messages=[
  {
    'role': 'user',
    'content': fullMessage,
  },
])

# Remove line breaks, as that breaks the piper command
llmResponse = ' '.join(response.message.content.splitlines())
print(llmResponse)

end = time.time()
lengthLLM = end - start
start = time.time()

os.system(f'echo "{llmResponse}" | .venv/bin/piper --model "{piperModel}" '
          '--output_file data/tts-output/prompt2.wav')

end = time.time()
lengthTTS = end - start
lengthTotal = lengthSTT + lengthLLM + lengthTTS

print("STT:", lengthSTT, "s, LLM:", lengthLLM, "s, TTS:", lengthTTS, "s, Total:", lengthTotal, "s")
