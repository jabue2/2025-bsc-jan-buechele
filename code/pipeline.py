from faster_whisper import WhisperModel
from ollama import chat
from ollama import ChatResponse
import os
import time

start = time.time()

# tiny, small, medium or large-v3
whisperModelSize = "small"
# gemmar3:1b, qwen2.5:1.5b, qwen2.5:0.5b, deepseek-r1:1.5b
llmModel = "gemma3:1b"
# low, medium, high, also different voices available
piperModel = 'en_US-lessac-low'

# Run on CPU with INT8, float32 also possible
sttModel = WhisperModel(whisperModelSize, device="cpu", compute_type="int8")

segments, info = sttModel.transcribe("data/stt-test-files/prompt1.wav", beam_size=5)

print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

fullTranscription = ""

for segment in segments:
    print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
    fullTranscription += segment.text

end = time.time()
lengthSTT = end - start
start = time.time()

# Give context to model, about how it should answer
context = ("Context: Generate an answer that is suitable and understandable for a child. You are a smart toy,"
           "so your answer should not be too long. Be precise and concise. Also the answer will be read"
           "out so, don't use symbols that can't be read, like emojis."
           "")

fullMessage = context + fullTranscription

# Get response from LLM
response: ChatResponse = chat(model=llmModel, messages=[
  {
    'role': 'user',
    'content': fullMessage,
  },
])

llmResponse = response.message.content
print(response.message.content)

end = time.time()
lengthLLM = end - start
start = time.time()

os.system(f"echo {llmResponse} | .venv/bin/piper --model {piperModel} "
          "--output_file data/tts-output/prompt1.wav --download_dir data/tts-models "
          "--data_dir data/tts-models ")

end = time.time()
lengthTTS = end - start
lengthTotal = lengthSTT + lengthLLM + lengthTTS

print("STT: ", lengthSTT, "s, LLM: ", lengthLLM, "s, TTS:", lengthTTS, "s, Total: ", lengthTotal, "s")
