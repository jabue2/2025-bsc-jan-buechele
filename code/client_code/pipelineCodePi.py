import wave
import os

#from piper.voice import PiperVoice
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment

from liveTranscriptionClient import listen_for_keyword
from keywordListenerClient import remote_listen_for_keyword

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

def localLiveTranscription(whisperModel):
    transcribed_text = listen_for_keyword(model_name=whisperModel, keyword="hey raspberry pi",
                                          command_end_silence_s=1.5, device_type="cpu", compute_type="int8",
                                          buffer_size_s=3, vad_threshold=0.5, min_silence_ms=500)
    print("\n" + "=" * 30)
    if isinstance(transcribed_text, Exception):
        print(f"Function returned an error: {transcribed_text}")
    elif transcribed_text is None:
        print("Function returned None (Bye command detected).")
    elif transcribed_text == "KeyboardInterrupt":
        print("Function stopped by KeyboardInterrupt.")
    else:
        print(f"Function returned keyword transcription: \"{transcribed_text}\"")
    print("=" * 30)
    return transcribed_text

async def serverLiveTranscription(whisperModel, serverURI):
    print("\n--- Starting Remote Keyword Listener ---")
    listen_result = await remote_listen_for_keyword(uri=serverURI, activation_keyword="hey raspberry pi",
                                                    termination_keyword="goodbye raspberry pi",
                                                    command_end_silence_s=1.5, stt_model=whisperModel,
                                                    vad_threshold=0.5, min_silence_ms=500, buffer_size_s=3)
    print("\n--- Stopping Remote Keyword Listener ---")
    return listen_result
