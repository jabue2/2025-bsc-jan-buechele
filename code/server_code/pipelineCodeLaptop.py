import numpy as np
import torch
import soundfile as sf

from kokoro import KPipeline
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment


# Handles STT on server
def fastWhisper(whisper_model, audiofile):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        sttModel = WhisperModel(whisper_model, device=device, compute_type="float16")
    else:
        sttModel = WhisperModel(whisper_model, device=device, compute_type="int8")

    # Ensure audio has the right frame rate
    audio = AudioSegment.from_wav(audiofile)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(audiofile, format="wav")

    segments, info = sttModel.transcribe(audiofile, beam_size=5)

    print("Detected language '%s' with probability %f" % (info.language, info.language_probability))

    full_transcription = ""

    for segment in segments:
        print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))
        full_transcription += segment.text

    return full_transcription


# Handles LLM on server
def llm(llm_model, transcription, conversation_history):
    # Give context to model, about how it should answer
    context = ("Generate an answer that is suitable and understandable for a child. You are a smart toy,"
               "so your answer should not be too long. Be precise and concise. Also the answer will be read"
               "out, so do NOT use symbols that can't be read, like emojis, faces or any other stuff of that sort."
               "Also you will be provided by a conversation history, so that you know the last questions and answers"
               "and can respond on them if necessary.")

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

    # Remove line breaks, as that breaks the stt model
    llm_response = response['message']['content']
    # llm_response = ' '.join(response.message.content.splitlines())
    print(llm_response)
    return llm_response


# Handles TTS on server
def kokoro(language, voice, llm_response):
    tts_pipeline = KPipeline(lang_code=language)
    tts_voice = voice

    # Generate, display, and save audio files in a loop.
    generator = tts_pipeline(
        llm_response, voice=tts_voice,
        speed=1, split_pattern=r'\n+'
    )

    # Collect all audio segments in a list
    audio_segments = []
    for gs, ps, audio in generator:
        audio_segments.append(audio)

    # Concatenate all segments along the time axis
    combined_audio = np.concatenate(audio_segments)

    # Write the combined audio to a single file
    sf.write('../../data/tts-output/output.wav', combined_audio, 24000)
    return "../../data/tts-output/output.wav"
