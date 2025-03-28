import wave

import numpy as np
import os
import soundfile as sf

from piper.voice import PiperVoice
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment


def fastWhisper(whisperModel, audioFile):
    sttModel = WhisperModel(whisperModel, device="cpu", compute_type="int8")

    # Ensure audio has the right frame rate
    audio = AudioSegment.from_wav(audioFile)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(audioFile, format="wav")

    segments, info = sttModel.transcribe(audioFile, beam_size=5)

    print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

    fullTranscription = ""

    for segment in segments:
        print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
        fullTranscription += segment.text

    return fullTranscription


def llm(llmModel, transcription):
    # Give context to model, about how it should answer
    context = ("Generate an answer that is suitable and understandable for a child. You are a smart toy,"
               "so your answer should not be too long. Be precise and concise. Also the answer will be read"
               "out, so do NOT use symbols that can't be read, like emojis, faces or any other stuff of that sort."
               "The prompt is the following:"
               "")

    fullMessage = context + transcription

    # Get response from LLM
    response: ChatResponse = chat(model=llmModel, messages=[
        {
            'role': 'user',
            'content': fullMessage,
        },
    ])

    # Remove line breaks, as that breaks the stt model
    llmResponse = ' '.join(response.message.content.splitlines())
    print(llmResponse)
    return llmResponse


def piper(piperModel, llmResponse, outputDir, outputFile):
    voice = PiperVoice.load(piperModel)
    wav_file = wave.open(os.path.join(outputDir, outputFile), "w")
    voice.synthesize(llmResponse, wav_file)
    return os.path.join(outputDir, outputFile)
