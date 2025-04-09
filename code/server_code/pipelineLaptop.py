from faster_whisper import WhisperModel
from ollama import chat
from ollama import ChatResponse
from kokoro import KPipeline
from IPython.display import display, Audio
import soundfile as sf
import os
import time
import numpy as np
from pydub import AudioSegment

start = time.time()

# tiny, small, medium or large-v3, distil-large-v3, turbo
whisperModelSize = "distil-large-v3"
# qwen2.5:14b, phi4:latest, llama3.1:8b, mistral:latest, gemma3:12b,
# deepseekr1:1.5b/8b/14b
llmModel = "llama3.1:8b"

# 'a' -> American English, 'b' -> British English
ttsPipeline = KPipeline(lang_code='b')
ttsVoice = 'af_heart'

# Run on GPU with float16, int8 also possible
sttModel = WhisperModel(whisperModelSize, device="cuda", compute_type="float16")

audio = AudioSegment.from_wav("data/stt-test-files/prompt2.wav")
audio = audio.set_channels(1).set_frame_rate(16000)

segments, info = sttModel.transcribe(audio, beam_size=5)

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

# Generate, display, and save audio files in a loop.
generator = ttsPipeline(
    llmResponse, voice=ttsVoice,
    speed=1, split_pattern=r'\n+'
)

# Collect all audio segments in a list
audio_segments = []
for gs, ps, audio in generator:
    audio_segments.append(audio)

# Concatenate all segments along the time axis
combined_audio = np.concatenate(audio_segments)

# Write the combined audio to a single file
sf.write('data/tts-output/prompt2.wav', combined_audio, 24000)

end = time.time()
lengthTTS = end - start
lengthTotal = lengthSTT + lengthLLM + lengthTTS

print("STT:", lengthSTT, "s, LLM:", lengthLLM, "s, TTS:", lengthTTS, "s, Total:", lengthTotal, "s")
