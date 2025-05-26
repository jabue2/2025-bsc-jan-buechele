import os
import gc
import numpy as np
import torch
import soundfile as sf
import code_directory.config as config

from kokoro import KPipeline
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment

project_root = config.project_root

# --- Module-level caches ---
_STT_MODELS: dict[str, WhisperModel] = {}
_TTS_PIPELINES: dict[tuple[str,str], KPipeline] = {}

# Handles STT on server
def fastWhisper(whisper_model, audiofile):
    if whisper_model not in _STT_MODELS:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        print(f"[fastWhisper] Loading model '{whisper_model}' on {device}/{compute_type}")
        _STT_MODELS[whisper_model] = WhisperModel(
            whisper_model, device=device, compute_type=compute_type
        )
    stt_model = _STT_MODELS[whisper_model]

    # Ensure audio has the right frame rate
    audio = AudioSegment.from_wav(audiofile)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(audiofile, format="wav")

    segments, info = stt_model.transcribe(audiofile, beam_size=5)

    print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

    full_transcription = ""

    for segment in segments:
        print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
        full_transcription += segment.text

    return full_transcription


# Handles LLM on server
def llm(llm_model, transcription, conversation_history):
    # Give context to model, about how it should answer
    context = config.LLM_CONTEXT

    current_messages = [
        {
            'role': 'system',
            'content': context
        }
    ]

    current_messages.extend(conversation_history)

    current_messages.append({'role': 'user', 'content': transcription})

    # Get response from LLM
    response: ChatResponse = chat(model=llm_model, messages=current_messages)

    llm_response = response['message']['content']
    print(llm_response)
    return llm_response


# Handles TTS on server
def kokoro(language, voice, llm_response):
    key = (language, voice)
    if key not in _TTS_PIPELINES:
        print(f"[kokoro] Loading TTS pipeline for {language}/{voice}")
        _TTS_PIPELINES[key] = KPipeline(lang_code=language)
    tts_pipeline = _TTS_PIPELINES[key]

    # Generate, display, and save audio files in a loop.
    generator = tts_pipeline(
        llm_response, voice=voice,
        speed=1, split_pattern=r'\n+'
    )

    # Collect all audio segments in a list
    audio_segments = []
    for gs, ps, audio in generator:
        audio_segments.append(audio)

    # Concatenate all segments along the time axis
    combined_audio = np.concatenate(audio_segments)

    # Write the combined audio to a single file
    sf.write(os.path.join(project_root, 'data/tts-output/output.wav'), combined_audio, 24000)

    del audio_segments, combined_audio
    torch.cuda.empty_cache()
    gc.collect()

    return os.path.join(project_root, "data/tts-output/output.wav")
