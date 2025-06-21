import os
import gc
import numpy as np
import torch
import pynvml
import soundfile as sf
import code_directory.config as config

from kokoro import KPipeline
from faster_whisper import WhisperModel
from ollama import ChatResponse, chat
from pydub import AudioSegment

project_root = config.project_root

pynvml.nvmlInit()
_nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
PYTHON_PID = os.getpid()

# --- Module-level caches ---
_STT_MODELS: dict[str, WhisperModel] = {}
_TTS_PIPELINES: dict[tuple[str,str], KPipeline] = {}

def get_proc_gpu_mem(pid: int) -> int:
    try:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(_nvml_handle)
    except AttributeError:
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses_v2(_nvml_handle)
    for pi in procs:
        if pi.pid == pid:
            return pi.usedGpuMemory
    return 0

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
    if 'qwen' in llm_model.lower() or 'deepseek' in llm_model.lower():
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

# Handles LLM on server
def llm(llm_model, transcription, conversation_history):
    # Give context to model, about how it should answer
    before_generating = get_proc_gpu_mem(PYTHON_PID)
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

    after_generating = get_proc_gpu_mem(PYTHON_PID)
    generate_delta = after_generating - before_generating

    llm_response = filter_thinking_from_response(llm_model, response['message']['content'])
    print(llm_response)
    return llm_response, generate_delta


# Handles TTS on server
def kokoro(language, voice, llm_response):
    key = (language, voice)
    if key not in _TTS_PIPELINES:
        before_cache = get_proc_gpu_mem(PYTHON_PID)
        print(f"[kokoro] Loading TTS pipeline for {language}/{voice}")
        _TTS_PIPELINES[key] = KPipeline(lang_code=language)
        after_cache = get_proc_gpu_mem(PYTHON_PID)
        baseline_mem = after_cache - before_cache
    else: baseline_mem = 0
    tts_pipeline = _TTS_PIPELINES[key]

    before_generating = get_proc_gpu_mem(PYTHON_PID)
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

    after_generating = get_proc_gpu_mem(PYTHON_PID)
    generate_delta = after_generating - before_generating

    # Write the combined audio to a single file
    sf.write(os.path.join(project_root, 'data/tts-output/output.wav'), combined_audio, 24000)

    del audio_segments, combined_audio
    torch.cuda.empty_cache()
    gc.collect()

    return os.path.join(project_root, "data/tts-output/output.wav"), generate_delta, baseline_mem
