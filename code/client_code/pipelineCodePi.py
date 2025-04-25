import wave
import os

# from piper.voice import PiperVoice
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment

from liveTranscriptionClient import listen_for_keyword
from wakewordTranscriptionClient import listen_for_keyword_oww
from keywordListenerClient import remote_listen_for_keyword
from wakewordTranscriptionServer import listen_oww_remote_transcribe


# Handles loca STT process
def fastWhisper(whisper_model, audiofile):
    stt_model = WhisperModel(whisper_model, device="cpu", compute_type="int8")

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


# Handles local LLM process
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

    # Remove line breaks, as that breaks the tts model
    llm_response = response['message']['content']
    # llm_response = ' '.join(response.message.content.splitlines())
    print(llm_response)
    return llm_response


# Handles local TTS process
def piper(piper_model, llm_response, output_dir, outputfile):
    voice = PiperVoice.load(piper_model)
    wav_file = wave.open(os.path.join(output_dir, outputfile), "w")
    voice.synthesize(llm_response, wav_file)
    return os.path.join(output_dir, outputfile)


# Handles local live transcription process
def localLiveTranscriptionOWW(oww_model, whisper_model, activation_keyword, termination_keyword, grace_period,
                              grace_period_s):
    transcribed_text = listen_for_keyword_oww(onnx_wakeword_path=oww_model, oww_activation_keyword=activation_keyword,
                                              whisper_model_name=whisper_model, termination_keyword=termination_keyword,
                                              command_end_silence_s=1.5, device_id=None, compute_type="int8",
                                              device_type="cpu", oww_threshold=0.5, grace_period=grace_period,
                                              grace_period_s=grace_period_s)
    print("\n" + "-" * 28)
    if transcribed_text is None:
        print("Function returned None (Termination command detected).")
    elif transcribed_text == "KeyboardInterrupt":
        print("Function stopped by KeyboardInterrupt.")
    else:
        print(f"Function returned keyword transcription: \"{transcribed_text}\"")
    print("-" * 28)
    return transcribed_text


def localLiveTranscription(whisper_model, activation_keyword, termination_keyword):
    transcribed_text = listen_for_keyword(model_name=whisper_model, activation_keyword=activation_keyword,
                                          termination_keyword=termination_keyword, command_end_silence_s=1.5,
                                          device_id=None, compute_type="int8", buffer_size_s=3, vad_threshold=0.5,
                                          min_silence_ms=500, device_type="cpu")
    print("\n" + "-" * 28)
    if transcribed_text is None:
        print("Function returned None (Termination command detected).")
    elif transcribed_text == "KeyboardInterrupt":
        print("Function stopped by KeyboardInterrupt.")
    else:
        print(f"Function returned keyword transcription: \"{transcribed_text}\"")
    print("-" * 28)
    return transcribed_text


# Handles server live transcription process
async def serverLiveTranscription(whisper_model, server_uri, activation_keyword, termination_keyword):
    print("\nStarting Remote Keyword Listener")
    listen_result = await remote_listen_for_keyword(uri=server_uri, activation_keyword=activation_keyword,
                                                    termination_keyword=termination_keyword,
                                                    command_end_silence_s=1.5, stt_model=whisper_model,
                                                    vad_threshold=0.5, min_silence_ms=500, buffer_size_s=3)
    print("\nStopping Remote Keyword Listener")
    return listen_result


# Handles server live transcription process
async def serverLiveTranscriptionOWW(oww_model, whisper_model, server_uri, activation_keyword, termination_keyword):
    print("\nStarting Remote Keyword Listener")
    listen_result = await listen_oww_remote_transcribe(uri=server_uri, onnx_wakeword_path=oww_model,
                                                       oww_activation_keyword=activation_keyword, oww_threshold=0.5,
                                                       pre_buffer_duration_s=1, termination_keyword=termination_keyword,
                                                       command_end_silence_s=1.5, stt_model=whisper_model,
                                                       vad_threshold=0.5, min_silence_ms=500, buffer_size_s=3)
    print("\nStopping Remote Keyword Listener")
    return listen_result
