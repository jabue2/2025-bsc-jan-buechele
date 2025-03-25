import wave

import numpy as np
import torch
import os
import soundfile as sf

from kokoro import KPipeline
#from piper.voice import PiperVoice
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment


def fastWhisper(whisperModel, audioFile):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        sttModel = WhisperModel(whisperModel, device=device, compute_type="float16")
    else:
        sttModel = WhisperModel(whisperModel, device=device, compute_type="int8")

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

def piper(piperModel, llmResponse):
    model = piperModel
    voice = PiperVoice.load(model)

    wav_file = wave.open("data/tts-output/output.wav", "w")
    audio = voice.synthesize(llmResponse, wav_file)
    wav_file.close()
    return audio

def kokoro(language, voice, llmResponse):
    ttsPipeline = KPipeline(lang_code=language)
    ttsVoice = voice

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
    sf.write('../data/tts-output/output.wav', combined_audio, 24000)
    return "../data/tts-output/output.wav"