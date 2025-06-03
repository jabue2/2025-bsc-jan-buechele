import wave
import os
import psutil

from piper.voice import PiperVoice
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment

from code_directory.client_code.wakewordTranscriptionClient import listen_for_keyword_oww
from code_directory.client_code.wakewordTranscriptionServer import listen_oww_remote_transcribe

import code_directory.config as config

_PIPER_VOICES: dict[str, PiperVoice] = {}

# Handles local STT process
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


def filter_thinking_from_response(llm_model: str, llm_response: str) -> str:
    """
    Filters out the thinking parts from LLM responses, particularly for DeepSeek models.

    Args:
        llm_model: The name of the LLM model used
        llm_response: The full response from the LLM

    Returns:
        The filtered response with thinking sections removed
    """
    # Check if this is a DeepSeek model
    if 'deepseek' in llm_model.lower():
        # Look for thinking tags and remove content between them
        # Handle different potential tag formats
        thinking_patterns = [
            ('<think>', '</think>'),
            ('<thinking>', '</thinking>'),
            ('<thoughts>', '</thoughts>')
        ]

        filtered_response = llm_response
        for start_tag, end_tag in thinking_patterns:
            # Continue filtering until no more patterns are found
            while start_tag in filtered_response and end_tag in filtered_response:
                start_idx = filtered_response.find(start_tag)
                end_idx = filtered_response.find(end_tag, start_idx) + len(end_tag)

                if start_idx != -1 and end_idx != -1:
                    # Remove the thinking section including tags
                    filtered_response = filtered_response[:start_idx] + filtered_response[end_idx:]
                else:
                    # Break if tags aren't properly paired
                    break

        return filtered_response.strip()

    # For non-DeepSeek models, return the original response
    return llm_response

# Handles local LLM process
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

    # Remove line breaks, as that breaks the tts model
    llm_response = filter_thinking_from_response(llm_model, response['message']['content'])
    print(llm_response)
    return llm_response


# Handles local TTS process
def piper(piper_model, llm_response, output_dir, outputfile):
    p = psutil.Process(os.getpid())
    ram_before = p.memory_info().rss / (1024**2)
    if piper_model not in _PIPER_VOICES:
        print(f"[piper] Loading Piper model '{piper_model}'…")
        _PIPER_VOICES[piper_model] = PiperVoice.load(piper_model)
    ram_after = p.memory_info().rss / (1024 ** 2)
    ram_delta = ram_after - ram_before
    voice = _PIPER_VOICES[piper_model]
    wav_file = wave.open(os.path.join(output_dir, outputfile), "w")
    voice.synthesize(llm_response, wav_file)
    return os.path.join(output_dir, outputfile), ram_delta


# Handles local live transcription process
def localLiveTranscriptionOWW(oww_model, oww_term_model, whisper_model, activation_keyword, termination_keyword):
    transcribed_text = listen_for_keyword_oww(onnx_wakeword_path=oww_model, onnx_term_model_path=oww_term_model,
                                              oww_activation_keyword=activation_keyword,
                                              whisper_model_name=whisper_model, termination_keyword=termination_keyword,
                                              command_end_silence_s=config.COMMAND_END_SILENCE,
                                              oww_threshold=config.OWW_THRESHOLD, device_id=config.DEVICE_ID)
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
async def serverLiveTranscriptionOWW(oww_model, oww_term_model, whisper_model, server_uri, activation_keyword,
                                     termination_keyword):
    print("\nStarting Remote Keyword Listener")
    listen_result = await listen_oww_remote_transcribe(uri=server_uri, onnx_wakeword_path=oww_model,
                                                       onnx_term_model_path=oww_term_model,
                                                       oww_activation_keyword=activation_keyword, oww_threshold=config.OWW_THRESHOLD,
                                                       pre_buffer_duration_s=config.PRE_BUFFER_DURATION_S,
                                                       termination_keyword=termination_keyword,
                                                       command_end_silence_s=config.COMMAND_END_SILENCE,
                                                       stt_model=whisper_model, device_id=config.DEVICE_ID)
    print("\nStopping Remote Keyword Listener")
    return listen_result
