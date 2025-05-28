# Disclaimer: Partly created with the help of Gemini AI
import asyncio
import csv
import json
import os
import sys
import time

import openwakeword
import psutil
import soundfile as sf
import sounddevice as sd
import pandas as pd
import websockets
from memory_profiler import memory_usage

import code_directory.config as config

# Configuration
SERVER_URI = config.SERVER_URI
INPUT_AUDIO_DIR = config.INPUT_AUDIO_DIR
OUTPUT_DIR = config.OUTPUT_DIR
CSV_FILE = config.CSV_FILE

LIVE_TRANSCRIPTION_STATUS = False
USE_CONVERSATION_HISTORY = False
USE_PREDEFINED_CONVERSATION_HISTORY = False

BASELINE_STT_SERVER = 0
OLLAMA_MEMORY = 0

BASELINE_STT_CLIENT = 0
BASELINE_TTS_CLIENT = 0

STT = "L"
LLM = "L"
TTS = "L"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Needed for import of functions from pipelineCodePi.py
project_root = config.project_root

from code_directory.client_code.pipelineCodePi import fastWhisper, llm, piper, localLiveTranscriptionOWW, \
    serverLiveTranscriptionOWW

# Default Model Parameters
DEFAULT_WHISPER_MODEL = config.DEFAULT_WHISPER_MODEL
DEFAULT_WHISPER_MODEL_LOCAL = config.DEFAULT_WHISPER_MODEL_LOCAL
DEFAULT_LLM_MODEL = config.DEFAULT_LLM_MODEL
DEFAULT_LLM_MODEL_LOCAL = config.DEFAULT_LLM_MODEL_LOCAL
DEFAULT_TTS_LANGUAGE = config.DEFAULT_TTS_LANGUAGE
DEFAULT_TTS_VOICE = config.DEFAULT_TTS_VOICE
DEFAULT_PIPER_MODEL = config.DEFAULT_PIPER_MODEL
DEFAULT_WAKEWORD_MODEL = config.DEFAULT_WAKEWORD_MODEL
DEFAULT_TERMINATION_KEYWORD_MODEL = config.DEFAULT_TERMINATION_KEYWORD_MODEL
DEFAULT_ACTIVATION_KEYWORD = config.DEFAULT_ACTIVATION_KEYWORD
DEFAULT_TERMINATION_KEYWORD = config.DEFAULT_TERMINATION_KEYWORD
MAX_HISTORY_LOCAL = config.MAX_HISTORY_LOCAL
MAX_HISTORY_SERVER = config.MAX_HISTORY_SERVER

conversation_history = []
predefined_conversation_history = config.conversation_history

# Type declarations for csv file
dtype_spec = config.dtype_spec


# Connects to server, sends request, receives response.
async def communicate_with_server(uri, input_data, input_type, output_type, operation, audio_metadata=None,
                                  model_params=None):
    global conversation_history, predefined_conversation_history, OLLAMA_MEMORY
    start_comm = time.time()
    if model_params is None: model_params = {}

    async with websockets.connect(uri, max_size=10 * 1024 * 1024) as websocket:
        # Prepare and Send Metadata
        request_metadata = {
            "input_type": input_type,
            "output_type": output_type,
            "operation": operation,
            "stt_model": model_params.get("stt_model", DEFAULT_WHISPER_MODEL),
            "llm_model": model_params.get("llm_model", DEFAULT_LLM_MODEL),
            "tts_language": model_params.get("tts_language", DEFAULT_TTS_LANGUAGE),
            "tts_voice": model_params.get("tts_voice", DEFAULT_TTS_VOICE),
            "conversation_history": predefined_conversation_history if USE_PREDEFINED_CONVERSATION_HISTORY else conversation_history
        }
        if input_type == "audio" and audio_metadata:
            request_metadata.update(audio_metadata)

        await websocket.send(json.dumps(request_metadata))
        print(f"Sent Metadata: {request_metadata}")

        # Prepare and Send Data
        if input_type == "audio":
            if not isinstance(input_data, bytes):
                raise TypeError("Audio input data must be bytes")
            data_to_send = input_data
            print(f"Sending Audio Data ({len(data_to_send)} bytes)...")
        elif input_type == "text":
            if not isinstance(input_data, str):
                raise TypeError("Text input data must be a string")
            data_to_send = input_data.encode('utf-8')
            print(f"Sending Text Data...")
        else:
            raise ValueError(f"Invalid input_type: {input_type}")

        await websocket.send(data_to_send)
        print("Data sent.")

        # Receive Response Metadata
        response_metadata_str = await websocket.recv()
        response_metadata = json.loads(response_metadata_str)
        OLLAMA_MEMORY = response_metadata.get("ollama_memory")
        addToCSVServer(response_metadata)
        if USE_CONVERSATION_HISTORY:
            new_conversation_history = response_metadata.get("conversation_history")
            if new_conversation_history:
                conversation_history = new_conversation_history
                if len(conversation_history) > MAX_HISTORY_SERVER * 2:
                    conversation_history = conversation_history[-(MAX_HISTORY_SERVER * 2):]
                print(json.dumps(conversation_history, indent=2))
        print(f"Received Response Metadata: {response_metadata}")

        if response_metadata.get("status") == "error":
            raise RuntimeError(f"Server Error: {response_metadata.get('error_message')}")

        # Receive Response Data
        if response_metadata.get("output_type"):
            response_data = await websocket.recv()
            actual_output_type = response_metadata["output_type"]
            print(f"Received Response Data (type: {actual_output_type}, size: {len(response_data)} bytes).")

            comm_time = time.time() - start_comm
            print(f"Server communication took {comm_time:.2f}s (includes server "
                  f"processing time: {response_metadata.get('processing_time_sec'):.2f}s)")

            if actual_output_type == "text":
                return response_data.decode('utf-8')
            elif actual_output_type == "audio":
                return response_data
            else:
                print("Warning: Unknown output type received from server.")
                return response_data
        else:
            print("Warning: Server reported success but provided no output type.")
            return None


# Runs local STT
def localSTT(audio_path):
    stt_start = time.time()
    print("Running local STT...")
    temp_audio_path = os.path.join(OUTPUT_DIR, "temp_local_stt_input.wav")
    with open(audio_path, "rb") as f_in, open(temp_audio_path, "wb") as f_out:
        f_out.write(f_in.read())
    transcription = fastWhisper(DEFAULT_WHISPER_MODEL_LOCAL, temp_audio_path)
    os.remove(temp_audio_path)
    stt_time = time.time() - stt_start
    addToCSVClient("stt", transcription, stt_time)
    print(f"Local STT finished in {stt_time:.2f}s.")
    return transcription


# Runs local LLM
def localLLM(transcription):
    global conversation_history, predefined_conversation_history
    llm_start = time.time()
    print("Running local LLM...")
    if USE_PREDEFINED_CONVERSATION_HISTORY:
        mem_samples, llm_response = memory_usage(
            (llm, (DEFAULT_LLM_MODEL_LOCAL, transcription, predefined_conversation_history), {}),
            retval=True,
            interval=0.001
        )
        analyse_memory_usage(mem_samples)
    else:
        mem_samples, llm_response = memory_usage(
            (llm, (DEFAULT_LLM_MODEL_LOCAL, transcription, conversation_history), {}),
            retval=True,
            interval=0.001
        )
        analyse_memory_usage(mem_samples)
    llm_response_cleaned = ' '.join(llm_response.splitlines())

    if USE_CONVERSATION_HISTORY:
        conversation_history.append({'role': 'user', 'content': transcription})
        conversation_history.append({'role': 'assistant', 'content': llm_response})

        if len(conversation_history) > MAX_HISTORY_LOCAL * 2:
            conversation_history = conversation_history[-(MAX_HISTORY_LOCAL * 2):]

    llm_time = time.time() - llm_start
    addToCSVClient("llm", llm_response_cleaned, llm_time, mem_samples)
    print(f"Local LLM finished in {llm_time:.2f}s.")
    return llm_response_cleaned


# Runs local TTS
def localTTS(llm_response, output_filename):
    global BASELINE_TTS_CLIENT
    tts_start = time.time()
    print("Running Local TTS...")
    # tts_audio_output = piper(DEFAULT_PIPER_MODEL, llm_response, OUTPUT_DIR, output_filename)
    mem_samples, ret = memory_usage(
        (piper, (DEFAULT_PIPER_MODEL, llm_response, OUTPUT_DIR, output_filename), {}),
        retval=True,
        interval=0.001
    )
    tts_audio_output, ram_delta = ret
    if BASELINE_TTS_CLIENT == 0:
        BASELINE_TTS_CLIENT = ram_delta
    analyse_memory_usage(mem_samples)
    tts_time = time.time() - tts_start
    addToCSVClient("tts", "", tts_time, mem_samples)
    print(f"Local TTS finished in {tts_time:.2f}s. Saved output in {tts_audio_output}")
    return tts_audio_output


def analyse_memory_usage(mem_samples):
    mem_at_start_call = mem_samples[0]
    peak_absolute_mem = max(mem_samples)  # Max RAM usage during the function

    # Amount of RAM used by the function (its peak contribution over its baseline)
    peak_increment_for_function = peak_absolute_mem - mem_at_start_call

    memory_stats = {
        "peak_abs_mem_mib": round(peak_absolute_mem, 2),
        "peak_increment_mib": round(peak_increment_for_function, 2),
        "mem_start_mib": round(mem_at_start_call, 2)
    }

    print(f"Memory Stats: {memory_stats}")


# Saves the audio data into a specific file
def saveAudio(response_audio_data, output_filename):
    if response_audio_data:
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        with open(output_path, "wb") as f:
            f.write(response_audio_data)
        print(f"Saved server response audio to: {output_path}")
        return output_path
    else:
        print("No audio data received from server.")
        return None


# Plays audio of the given file path
def playLocalAudio(audiofile):
    data, fs = sf.read(audiofile, dtype='float32')
    print(f"Read audio: {len(data)} samples, Sample rate: {fs} Hz")
    # sd.play(data, fs)
    # sd.wait()
    print("Playback finished.")


# Creates a new entry in the csv file for the current operation
def newCSVEntry(operation, live_transcription, stt_model, llm_model, tts_model):
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    next_index = 1
    if not df.empty:
        next_index = df['Index'].max() + 1
    new_row_df = pd.DataFrame([[next_index, operation, live_transcription, stt_model,
                                llm_model, tts_model, " ", " ", 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                              columns=df.columns)
    df_combined = pd.concat([df, new_row_df], ignore_index=True)
    df_combined.to_csv(CSV_FILE, index=False)


def calc_peak_memory_server(df, index, stt_delta, llm_delta, tts_delta, tts_baseline):
    if STT == "S" and LLM == TTS == "L":
        df.loc[df['Index'] == index, 'Peak Memory Usage Server'] = BASELINE_STT_SERVER + stt_delta
    elif STT == LLM == "S" and TTS == "L":
        peak1 = BASELINE_STT_SERVER + stt_delta + OLLAMA_MEMORY
        peak2 = BASELINE_STT_SERVER + OLLAMA_MEMORY + llm_delta
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak1
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak2: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak2
    elif STT == TTS == "S" and LLM == "L":
        peak1 = BASELINE_STT_SERVER + stt_delta + tts_baseline
        peak2 = BASELINE_STT_SERVER + tts_baseline + tts_delta
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak1
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak2: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak2
    elif LLM == "S" and STT == TTS == "L":
        df.loc[df['Index'] == index, 'Peak Memory Usage Server'] = OLLAMA_MEMORY + llm_delta
    elif LLM == TTS == "S" and STT == "L":
        peak1 = OLLAMA_MEMORY + llm_delta + tts_baseline
        peak2 = OLLAMA_MEMORY + tts_baseline + tts_delta
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak1
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak2: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak2
    elif TTS == "S" and STT == LLM == "L":
        df.loc[df['Index'] == index, 'Peak Memory Usage Server'] = tts_baseline + tts_delta
    elif STT == LLM == TTS == "S":
        peak1 = BASELINE_STT_SERVER + stt_delta + OLLAMA_MEMORY + tts_baseline
        peak2 = BASELINE_STT_SERVER + OLLAMA_MEMORY + llm_delta + tts_baseline
        peak3 = BASELINE_STT_SERVER + OLLAMA_MEMORY + tts_baseline + tts_delta
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak1
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak2: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak2
        if df.loc[df['Index'] == index, 'Peak Memory Usage Server'].iloc[0] < peak3: df.loc[
            df['Index'] == index, 'Peak Memory Usage Server'] = peak3


# Adds information into the csv file from the server processes
def addToCSVServer(response_metadata):
    prompt = response_metadata["prompt"]
    llm_response = response_metadata["llm_response"]
    perf_times = response_metadata["perf_times"]
    processing_time_sec = response_metadata["processing_time_sec"]
    tts_baseline = response_metadata["tts_baseline"]
    tts_delta = response_metadata["tts_delta"]
    llm_delta = response_metadata["llm_delta"]

    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    index = df['Index'].max()
    current_time = df.loc[df['Index'] == index, 'Processing Time']
    if prompt != "":
        df.loc[df['Index'] == index, 'Prompt'] = prompt
    if llm_response != "":
        df.loc[df['Index'] == index, 'LLM Response'] = llm_response
    if 'stt' in perf_times:
        stt_time = perf_times['stt']
        df.loc[df['Index'] == index, 'STT Server'] = round(stt_time, 2)
    if 'llm' in perf_times:
        llm_time = perf_times['llm']
        df.loc[df['Index'] == index, 'LLM Server'] = round(llm_time, 2)
        df.loc[df['Index'] == index, 'Memory LLM Server'] = llm_delta + OLLAMA_MEMORY
    if 'tts' in perf_times:
        tts_time = perf_times['tts']
        df.loc[df['Index'] == index, 'TTS Server'] = round(tts_time, 2)
        df.loc[df['Index'] == index, 'Memory TTS Server'] = tts_baseline + tts_delta
    calc_peak_memory_server(df, index, 0, llm_delta, tts_delta, tts_baseline)
    scalar_value = current_time.iloc[0]
    current_time_float = float(scalar_value)
    current_time_float += processing_time_sec
    df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
    df.to_csv(CSV_FILE, index=False)


def get_ollama_total_memory_usage_mb_linux():
    """
    Finds all Ollama processes on Linux and returns their *total* Resident Set Size (RSS) memory usage in MB.
    Returns 0.0 if no Ollama processes are found or cannot be accessed.
    """
    ollama_process_name = "ollama"
    total_rss_mb = 0.0
    found_ollama = False

    for proc in psutil.process_iter(['pid', 'name', 'memory_info']):
        try:
            if proc.info['name'] == ollama_process_name:
                found_ollama = True
                # Get memory info (RSS) and add to total
                rss_mb = proc.info['memory_info'].rss / (1024 * 1024)
                total_rss_mb += rss_mb
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue  # Skip processes that can't be accessed

    if not found_ollama:
        print("No Ollama processes found.")  # Optional: print a message if none are found
        return 0.0
    return total_rss_mb


def calc_peak_memory_client(df, index, mem_samples):
    ollama_memory = get_ollama_total_memory_usage_mb_linux()
    if STT == "L" and LLM == TTS == "S":
        df.loc[df['Index'] == index, 'Peak Memory Usage Client'] = round(max(mem_samples) + BASELINE_STT_CLIENT, 2)
    elif STT == LLM == "L" and TTS == "S":
        peak1 = round(max(mem_samples) + BASELINE_STT_CLIENT + ollama_memory, 2)
        if df.loc[df['Index'] == index, 'Peak Memory Usage Client'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Client'] = peak1
    elif STT == TTS == "L" and LLM == "S":
        peak1 = round(max(mem_samples) + BASELINE_STT_CLIENT + BASELINE_TTS_CLIENT, 2)
        if df.loc[df['Index'] == index, 'Peak Memory Usage Client'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Client'] = peak1
    elif LLM == "L" and STT == TTS == "S":
        df.loc[df['Index'] == index, 'Peak Memory Usage Client'] = round(max(mem_samples) + ollama_memory, 2)
    elif LLM == TTS == "L" and STT == "S":
        peak1 = round(max(mem_samples) + ollama_memory + BASELINE_TTS_CLIENT, 2)
        if df.loc[df['Index'] == index, 'Peak Memory Usage Client'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Client'] = peak1
    elif TTS == "L" and STT == LLM == "S":
        df.loc[df['Index'] == index, 'Peak Memory Usage Client'] = round(max(mem_samples) + BASELINE_TTS_CLIENT, 2)
    elif STT == LLM == TTS == "L":
        peak1 = round(max(mem_samples) + BASELINE_STT_CLIENT + ollama_memory + BASELINE_TTS_CLIENT, 2)
        if df.loc[df['Index'] == index, 'Peak Memory Usage Client'].iloc[0] < peak1: df.loc[
            df['Index'] == index, 'Peak Memory Usage Client'] = peak1


# Adds information into the csv file from the client processes
def addToCSVClient(operation, text, time_taken, mem_samples):
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    index = df['Index'].max()
    if operation == "stt":
        df.loc[df['Index'] == index, 'Prompt'] = text
        df.loc[df['Index'] == index, 'STT Client'] = round(time_taken, 2)
        current_time = df.loc[df['Index'] == index, 'Processing Time']
        scalar_value = current_time.iloc[0]
        current_time_float = float(scalar_value)
        current_time_float += time_taken
        df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
        df.loc[df['Index'] == index, 'Memory STT Client'] = round(
            max(mem_samples) - mem_samples[0] + BASELINE_STT_CLIENT, 2)
    elif operation == "llm":
        df.loc[df['Index'] == index, 'LLM Response'] = text
        df.loc[df['Index'] == index, 'LLM Client'] = round(time_taken, 2)
        current_time = df.loc[df['Index'] == index, 'Processing Time']
        scalar_value = current_time.iloc[0]
        current_time_float = float(scalar_value)
        current_time_float += time_taken
        df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
        ollama_memory_usage = get_ollama_total_memory_usage_mb_linux()
        df.loc[df['Index'] == index, 'Memory LLM Client'] = round(
            ollama_memory_usage + (max(mem_samples) - mem_samples[0]), 2)
    elif operation == "tts":
        df.loc[df['Index'] == index, 'TTS Client'] = round(time_taken, 2)
        current_time = df.loc[df['Index'] == index, 'Processing Time']
        scalar_value = current_time.iloc[0]
        current_time_float = float(scalar_value)
        current_time_float += time_taken
        df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
        df.loc[df['Index'] == index, 'Memory TTS Client'] = round(
            max(mem_samples) - mem_samples[0] + BASELINE_TTS_CLIENT, 2)
    calc_peak_memory_client(df, index, mem_samples)
    df.to_csv(CSV_FILE, index=False)


# Adds total processing time into the csv file
def addTotalTimeToCSV(total_time):
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    index = df['Index'].max()
    df.loc[df['Index'] == index, 'Total Time'] = round(total_time, 2)
    df.to_csv(CSV_FILE, index=False)


# Adds run info to the csv file when transcription is happening on the server
def addToCSVServerTranscription(prompt, time_taken, baseline_stt, delta_stt):
    global BASELINE_STT_SERVER
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    index = df['Index'].max()
    df.loc[df['Index'] == index, 'Prompt'] = prompt
    df.loc[df['Index'] == index, 'STT Server'] = round(time_taken, 2)
    current_time = df.loc[df['Index'] == index, 'Processing Time']
    scalar_value = current_time.iloc[0]
    current_time_float = float(scalar_value)
    current_time_float += time_taken
    df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
    if baseline_stt == 0:
        df.loc[df['Index'] == index, 'Memory STT Server'] = BASELINE_STT_SERVER + delta_stt
    else:
        df.loc[df['Index'] == index, 'Memory STT Server'] = baseline_stt + delta_stt
        BASELINE_STT_SERVER = baseline_stt
    calc_peak_memory_server(df, index, delta_stt, 0, 0, 0)
    df.to_csv(CSV_FILE, index=False)


# Sends audio, server does STT->LLM->TTS, client receives audio.
async def run_full_pipeline_on_server(audio_path, output_filename="server_full_output.wav"):
    global conversation_history
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTS LLMS TTSS", False, DEFAULT_WHISPER_MODEL, DEFAULT_LLM_MODEL,
                    DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
        print(f"\n--- Running Full Pipeline on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            with open(audio_path, "rb") as f:
                audio_data = f.read()

            info = sf.info(audio_path)
            audio_meta = {"format": "wav", "sample_rate": info.samplerate, "channels": info.channels}

            response_audio_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=audio_data,
                input_type="audio",
                output_type="audio",
                operation="stt_llm_tts",
                audio_metadata=audio_meta
            )

            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)
            return saveAudio(response_audio_data, output_filename)

        except Exception as e:
            print(f"Error in run_full_pipeline_on_server: {e}")
            return None
    else:
        print(f"\n--- Running Full Pipeline on Server with Live Transcription ---")
        while True:
            listen_result, time_to_return, time_sent, baseline_stt, delta_stt = await serverLiveTranscriptionOWW(
                DEFAULT_WAKEWORD_MODEL,
                DEFAULT_TERMINATION_KEYWORD_MODEL,
                DEFAULT_WHISPER_MODEL, SERVER_URI,
                DEFAULT_ACTIVATION_KEYWORD,
                DEFAULT_TERMINATION_KEYWORD)
            print("-" * 28)
            print("Remote Listener Result:")
            if listen_result is None or listen_result == "Listener terminated":
                print("  Termination keyword detected or connection closed.")
                break

            full_transcription_time = (time.time() - time_sent) + time_to_return

            start_time = time.time()
            newCSVEntry("STTS LLMS TTSS", True, DEFAULT_WHISPER_MODEL, DEFAULT_LLM_MODEL,
                        DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
            addToCSVServerTranscription(listen_result, time_to_return, baseline_stt, delta_stt)
            print(f"  Detected Command: \"{listen_result}\"")
            print("\n--- Processing detected command ---")
            try:
                response_audio_data = await communicate_with_server(
                    uri=SERVER_URI,
                    input_data=listen_result,
                    input_type="text",
                    output_type="audio",
                    operation="llm_tts"
                )

                audiofile = saveAudio(response_audio_data, output_filename)
                total_time = (time.time() - start_time) + full_transcription_time
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            except Exception as e:
                print(f"Error in run_full_pipeline_on_server: {e}")
        print("Live Transcription has ended.")
    conversation_history.clear()
    return None


# Runs STT locally, sends text to server for LLM->TTS, receives audio.
async def run_stt_locally_llm_tts_on_server(audio_path, output_filename="localSTT_serverLLMTTS_output.wav"):
    global conversation_history, BASELINE_STT_CLIENT
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTL LLMS TTSS", False, DEFAULT_WHISPER_MODEL_LOCAL,
                    DEFAULT_LLM_MODEL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
        print(f"\n--- Running STT Locally, LLM+TTS on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            transcription = localSTT(audio_path)

            response_audio_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=transcription,
                input_type="text",
                output_type="audio",
                operation="llm_tts"
            )

            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)
            return saveAudio(response_audio_data, output_filename)

        except Exception as e:
            print(f"Error in run_stt_locally_llm_tts_on_server: {e}")
            return None
    else:
        print(f"\n--- Running STT Locally, LLM+TTS on Server with Live Transcription ---")
        try:
            while True:
                mem_samples, transcription_response = memory_usage(
                    (localLiveTranscriptionOWW, (DEFAULT_WAKEWORD_MODEL, DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                 DEFAULT_WHISPER_MODEL_LOCAL, DEFAULT_ACTIVATION_KEYWORD,
                                                 DEFAULT_TERMINATION_KEYWORD), {}),
                    retval=True,
                    interval=0.001
                )
                transcription, time_to_return, baseline_ram = transcription_response
                if BASELINE_STT_CLIENT == 0:
                    BASELINE_STT_CLIENT = baseline_ram
                analyse_memory_usage(mem_samples)

                if transcription is None: break

                start_time = time.time()
                newCSVEntry("STTL LLMS TTSS", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
                addToCSVClient("stt", transcription, time_to_return, mem_samples)

                response_audio_data = await communicate_with_server(
                    uri=SERVER_URI,
                    input_data=transcription,
                    input_type="text",
                    output_type="audio",
                    operation="llm_tts"
                )

                audiofile = saveAudio(response_audio_data, output_filename)
                total_time = (time.time() - start_time) + time_to_return
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            print("Live Transcription has ended.")
        except Exception as e:
            print(f"Error in run_stt_locally_llm_tts_on_server: {e}")
            return None
    conversation_history.clear()
    return None


# Runs STT and LLM locally, sends text to server for TTS, receives audio.
async def run_stt_llm_locally_tts_on_server(audio_path, output_filename="localSTTLLM_serverTTS_output.wav"):
    global conversation_history, BASELINE_STT_CLIENT
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTL LLML TTSS", False, DEFAULT_WHISPER_MODEL_LOCAL,
                    DEFAULT_LLM_MODEL_LOCAL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
        print(f"\n--- Running STT+LLM Locally, TTS on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            transcription = localSTT(audio_path)
            llm_response = localLLM(transcription)

            response_audio_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=llm_response,
                input_type="text",
                output_type="audio",
                operation="tts"
            )

            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)
            return saveAudio(response_audio_data, output_filename)

        except Exception as e:
            print(f"Error in run_stt_llm_locally_tts_on_server: {e}")
            return None
    else:
        print(f"\n--- Running STT+LLM Locally, TTS on Server with Live Transcription ---")
        try:
            while True:
                mem_samples, transcription_response = memory_usage(
                    (localLiveTranscriptionOWW, (DEFAULT_WAKEWORD_MODEL, DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                 DEFAULT_WHISPER_MODEL_LOCAL, DEFAULT_ACTIVATION_KEYWORD,
                                                 DEFAULT_TERMINATION_KEYWORD), {}),
                    retval=True,
                    interval=0.001
                )
                transcription, time_to_return, baseline_ram = transcription_response
                if BASELINE_STT_CLIENT == 0:
                    BASELINE_STT_CLIENT = baseline_ram
                analyse_memory_usage(mem_samples)

                if transcription is None: break

                start_time = time.time()
                newCSVEntry("STTL LLML TTSS", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
                addToCSVClient("stt", transcription, time_to_return, mem_samples)

                llm_response = localLLM(transcription)

                response_audio_data = await communicate_with_server(
                    uri=SERVER_URI,
                    input_data=llm_response,
                    input_type="text",
                    output_type="audio",
                    operation="tts"
                )

                audiofile = saveAudio(response_audio_data, output_filename)
                total_time = (time.time() - start_time) + time_to_return
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            print("Live Transcription has ended.")
        except Exception as e:
            print(f"Error in run_stt_llm_locally_tts_on_server: {e}")
            return None
    conversation_history.clear()
    return None


# Runs TTS locally, sends audio to server for STT->LLM, receives text.
async def run_tts_locally_stt_llm_on_server(audio_path, output_filename="localTTS_serverSTTLLM_output.wav"):
    global conversation_history
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTS LLMS TTSL", False, DEFAULT_WHISPER_MODEL,
                    DEFAULT_LLM_MODEL, DEFAULT_PIPER_MODEL)
        print(f"\n--- Running TTS Locally, STT+LLM on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            with open(audio_path, "rb") as f:
                audio_data = f.read()

            info = sf.info(audio_path)
            audio_meta = {"format": "wav", "sample_rate": info.samplerate, "channels": info.channels}

            response_text_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=audio_data,
                input_type="audio",
                output_type="text",
                operation="stt_llm",
                audio_metadata=audio_meta
            )

            localTTS(response_text_data, output_filename)
            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)

        except Exception as e:
            print(f"Error in run_tts_locally_stt_llm_on_server: {e}")
            return None
    else:
        print(f"\n--- Running TTS Locally, STT+LLM on Server with Live Transcription ---")
        while True:
            listen_result, time_to_return, time_sent, baseline_stt, delta_stt = await serverLiveTranscriptionOWW(
                DEFAULT_WAKEWORD_MODEL,
                DEFAULT_TERMINATION_KEYWORD_MODEL,
                DEFAULT_WHISPER_MODEL,
                SERVER_URI,
                DEFAULT_ACTIVATION_KEYWORD,
                DEFAULT_TERMINATION_KEYWORD)
            print("-" * 28)
            print("Remote Listener Result:")
            if listen_result is None or listen_result == "Listener terminated":
                print("  Termination keyword detected or connection closed.")
                break

            full_transcription_time = (time.time() - time_sent) + time_to_return

            start_time = time.time()
            newCSVEntry("STTS LLMS TTSL", True, DEFAULT_WHISPER_MODEL,
                        DEFAULT_LLM_MODEL, DEFAULT_PIPER_MODEL)
            addToCSVServerTranscription(listen_result, time_to_return, baseline_stt, delta_stt)
            print(f"  Detected Command: \"{listen_result}\"")
            print("\n--- Processing detected command ---")
            try:
                response_text_data = await communicate_with_server(
                    uri=SERVER_URI,
                    input_data=listen_result,
                    input_type="text",
                    output_type="text",
                    operation="llm"
                )

                audiofile = localTTS(response_text_data, output_filename)
                total_time = (time.time() - start_time) + full_transcription_time
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            except Exception as e:
                print(f"Error in run_tts_locally_stt_llm_on_server: {e}")
        print("Live Transcription has ended.")
    conversation_history.clear()
    return None


# Runs STT and TTS locally, sends text to server for LLM, receives text.
async def run_stt_tts_locally_llm_on_server(audio_path, output_filename="localSTTTTS_serverLLM_output.wav"):
    global conversation_history, BASELINE_STT_CLIENT
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTL LLMS TTSL", False, DEFAULT_WHISPER_MODEL_LOCAL,
                    DEFAULT_LLM_MODEL, DEFAULT_PIPER_MODEL)
        print(f"\n--- Running STT+TTS Locally, LLM on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            transcription = localSTT(audio_path)

            response_text_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=transcription,
                input_type="text",
                output_type="text",
                operation="llm"
            )

            localTTS(response_text_data, output_filename)
            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)

        except Exception as e:
            print(f"Error in run_stt_tts_locally_llm_on_server: {e}")
            return None
    else:
        try:
            print(f"\n--- Running STT+TTS Locally, LLM on Server with Live Transcription ---")
            while True:
                mem_samples, transcription_response = memory_usage(
                    (localLiveTranscriptionOWW, (DEFAULT_WAKEWORD_MODEL, DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                 DEFAULT_WHISPER_MODEL_LOCAL, DEFAULT_ACTIVATION_KEYWORD,
                                                 DEFAULT_TERMINATION_KEYWORD), {}),
                    retval=True,
                    interval=0.001
                )
                transcription, time_to_return, baseline_ram = transcription_response
                if BASELINE_STT_CLIENT == 0:
                    BASELINE_STT_CLIENT = baseline_ram
                analyse_memory_usage(mem_samples)
                if transcription is None: break

                start_time = time.time()
                newCSVEntry("STTL LLMS TTSL", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL, DEFAULT_PIPER_MODEL)
                addToCSVClient("stt", transcription, time_to_return, mem_samples)

                response_text_data = await communicate_with_server(
                    uri=SERVER_URI,
                    input_data=transcription,
                    input_type="text",
                    output_type="text",
                    operation="llm"
                )

                audiofile = localTTS(response_text_data, output_filename)
                total_time = (time.time() - start_time) + time_to_return
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            print("Live Transcription has ended.")
        except Exception as e:
            print(f"Error in run_stt_tts_locally_llm_on_server: {e}")
    conversation_history.clear()
    return None


# Runs LLM and TTS locally, sends audio to server for STT, receives text.
async def run_llm_tts_locally_stt_on_server(audio_path, output_filename="localLLMTTS_serverSTT_output.wav"):
    global conversation_history
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTS LLML TTSL", False, DEFAULT_WHISPER_MODEL,
                    DEFAULT_LLM_MODEL_LOCAL, DEFAULT_PIPER_MODEL)
        print(f"\n--- Running LLM+TTS Locally, STT on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            with open(audio_path, "rb") as f:
                audio_data = f.read()

            info = sf.info(audio_path)
            audio_meta = {"format": "wav", "sample_rate": info.samplerate, "channels": info.channels}

            response_text_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=audio_data,
                input_type="audio",
                output_type="text",
                operation="stt",
                audio_metadata=audio_meta
            )

            llm_response = localLLM(response_text_data)
            localTTS(llm_response, output_filename)
            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)

        except Exception as e:
            print(f"Error in run_llm_tts_locally_stt_on_server: {e}")
            return None
    else:
        print(f"\n--- Running LLM+TTS Locally, STT on Server with Live Transcription ---")
        try:
            while True:
                listen_result, time_to_return, time_sent, baseline_stt, delta_stt = await serverLiveTranscriptionOWW(
                    DEFAULT_WAKEWORD_MODEL,
                    DEFAULT_TERMINATION_KEYWORD_MODEL,
                    DEFAULT_WHISPER_MODEL,
                    SERVER_URI,
                    DEFAULT_ACTIVATION_KEYWORD,
                    DEFAULT_TERMINATION_KEYWORD)
                print("-" * 28)
                print("Remote Listener Result:")
                if listen_result is None or listen_result == "Listener terminated":
                    print("  Termination keyword detected or connection closed.")
                    break

                full_transcription_time = (time.time() - time_sent) + time_to_return

                start_time = time.time()
                newCSVEntry("STTS LLML TTSL", True, DEFAULT_WHISPER_MODEL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_PIPER_MODEL)
                addToCSVServerTranscription(listen_result, time_to_return, baseline_stt, delta_stt)
                print(f"  Detected Command: \"{listen_result}\"")
                print("\n--- Processing detected command ---")
                llm_response = localLLM(listen_result)
                audiofile = localTTS(llm_response, output_filename)
                total_time = (time.time() - start_time) + full_transcription_time
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            print("Live Transcription has ended.")
        except Exception as e:
            print(f"Error in run_llm_tts_locally_stt_on_server: {e}")
    conversation_history.clear()
    return None


# Runs LLM locally, sends audio to server for STT and then text to server for TTS, receives text and audio.
async def run_llm_locally_stt_tts_on_server(audio_path, output_filename="localLLM_serverSTTTTS_output.wav"):
    global conversation_history
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTS LLML TTSS", False, DEFAULT_WHISPER_MODEL,
                    DEFAULT_LLM_MODEL_LOCAL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
        print(f"\n--- Running LLM Locally, STT+TTS on Server for: {audio_path} ---")
        try:
            start_time = time.time()
            with open(audio_path, "rb") as f:
                audio_data = f.read()

            info = sf.info(audio_path)
            audio_meta = {"format": "wav", "sample_rate": info.samplerate, "channels": info.channels}

            response_text_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=audio_data,
                input_type="audio",
                output_type="text",
                operation="stt",
                audio_metadata=audio_meta
            )

            llm_response = localLLM(response_text_data)

            response_audio_data = await communicate_with_server(
                uri=SERVER_URI,
                input_data=llm_response,
                input_type="text",
                output_type="audio",
                operation="tts"
            )

            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)
            return saveAudio(response_audio_data, output_filename)

        except Exception as e:
            print(f"Error in run_llm_locally_stt_tts_on_server: {e}")
            return None
    else:
        print(f"\n--- Running LLM Locally, STT+TTS on Server with Live Transcription ---")
        try:
            while True:
                listen_result, time_to_return, time_sent, baseline_stt, delta_stt = await serverLiveTranscriptionOWW(
                    DEFAULT_WAKEWORD_MODEL,
                    DEFAULT_TERMINATION_KEYWORD_MODEL,
                    DEFAULT_WHISPER_MODEL,
                    SERVER_URI,
                    DEFAULT_ACTIVATION_KEYWORD,
                    DEFAULT_TERMINATION_KEYWORD)
                print("-" * 28)
                print("Remote Listener Result:")
                if listen_result is None or listen_result == "Listener terminated":
                    print("  Termination keyword detected or connection closed.")
                    break

                full_transcription_time = (time.time() - time_sent) + time_to_return

                start_time = time.time()
                newCSVEntry("STTS LLML TTSS", True, DEFAULT_WHISPER_MODEL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
                addToCSVServerTranscription(listen_result, time_to_return, baseline_stt, delta_stt)
                print(f"  Detected Command: \"{listen_result}\"")
                print("\n--- Processing detected command ---")
                llm_response = localLLM(listen_result)

                response_audio_data = await communicate_with_server(
                    uri=SERVER_URI,
                    input_data=llm_response,
                    input_type="text",
                    output_type="audio",
                    operation="tts"
                )

                audiofile = saveAudio(response_audio_data, output_filename)
                total_time = (time.time() - start_time) + full_transcription_time
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            print("Live Transcription has ended.")
        except Exception as e:
            print(f"Error in run_llm_locally_stt_tts_on_server: {e}")
    conversation_history.clear()
    return None


# Runs the full pipeline locally.
async def run_full_pipeline_locally(audio_path, output_filename="local_full.wav"):
    global conversation_history, BASELINE_STT_CLIENT
    if not LIVE_TRANSCRIPTION_STATUS:
        newCSVEntry("STTL LLML TTSL", False, DEFAULT_WHISPER_MODEL_LOCAL,
                    DEFAULT_LLM_MODEL_LOCAL, DEFAULT_PIPER_MODEL)
        print(f"\n--- Running full pipeline locally for: {audio_path} ---")
        try:
            start_time = time.time()
            transcription = localSTT(audio_path)
            llm_response = localLLM(transcription)
            localTTS(llm_response, output_filename)
            total_time = time.time() - start_time
            addTotalTimeToCSV(total_time)

        except Exception as e:
            print(f"Error in run_full_pipeline_locally: {e}")
            return None
    else:
        print(f"\n--- Running full pipeline locally with Live Transcription ---")
        try:
            while True:
                mem_samples, transcription_response = memory_usage(
                    (localLiveTranscriptionOWW, (DEFAULT_WAKEWORD_MODEL, DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                 DEFAULT_WHISPER_MODEL_LOCAL, DEFAULT_ACTIVATION_KEYWORD,
                                                 DEFAULT_TERMINATION_KEYWORD), {}),
                    retval=True,
                    interval=0.001
                )
                transcription, time_to_return, baseline_ram = transcription_response
                if BASELINE_STT_CLIENT == 0:
                    BASELINE_STT_CLIENT = baseline_ram
                analyse_memory_usage(mem_samples)
                if transcription is None: break
                start_time = time.time()
                newCSVEntry("STTL LLML TTSL", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_PIPER_MODEL)
                addToCSVClient("stt", transcription, time_to_return, mem_samples)
                llm_response = localLLM(transcription)
                audiofile = localTTS(llm_response, output_filename)
                total_time = (time.time() - start_time) + time_to_return
                addTotalTimeToCSV(total_time)
                playLocalAudio(audiofile)
                print("Resuming with Live Transcription...")
                print("-" * 28)
            print("Live Transcription has ended.")
        except Exception as e:
            print(f"Error in run_full_pipeline_locally: {e}")
            return None
    conversation_history.clear()
    return None


async def main_client():
    # Configuration
    global LIVE_TRANSCRIPTION_STATUS, USE_CONVERSATION_HISTORY, USE_PREDEFINED_CONVERSATION_HISTORY, STT, LLM, TTS
    # This runs only one time and downloads all the necessary models
    openwakeword.utils.download_models()
    default_audio_filename = "prompt1.wav"  # Default audio file to start with
    current_audio_filename = default_audio_filename
    test_audio = os.path.join(INPUT_AUDIO_DIR, current_audio_filename)

    print("-" * 40)
    print("Starting Client Application")
    print(f"Audio Input Directory: {INPUT_AUDIO_DIR}")
    print("-" * 40)

    # Initial check for the default audio file
    if not os.path.exists(test_audio):
        print(f"Warning: Default test audio file not found at {test_audio}")
        print("You may need to change the input file via the menu.")

    while True:
        test_audio = os.path.join(INPUT_AUDIO_DIR, current_audio_filename)

        print("\n--- Client Workflow Menu ---")
        print(f"Current Input Audio: {current_audio_filename} (in {INPUT_AUDIO_DIR})")
        print("-" * 28)
        var = "Activated" if LIVE_TRANSCRIPTION_STATUS else "Deactivated"
        var1 = "On" if USE_CONVERSATION_HISTORY else "Off"
        var2 = "On" if USE_PREDEFINED_CONVERSATION_HISTORY else "Off"
        print(f"Live Transcription Status: {var}")
        print(f"Conversation History: {var1}")
        print(f"Predefined Conversation History: {var2}")
        print("-" * 28)
        print("Workflow Options:")
        print("  1. Run Full Pipeline locally")
        print("  2. Run Full Pipeline on Server")
        print("  3. Run STT Locally, LLM+TTS on Server")
        print("  4. Run STT+LLM Locally, TTS on Server")
        print("  5. Run STT+TTS Locally, LLM on Server")
        print("  6. Run LLM Locally, STT+TTS on Server")
        print("  7. Run LLM+TTS Locally, STT on Server")
        print("  8. Run TTS Locally, STT+LLM on Server")

        print("\nOther Options:")
        print("  C. Change Input Audio File")
        print("  T. Toggle Live Transcription")
        print("  H. Toggle Conversation History")
        print("  P. Toggle Predefined Conversation History")
        print("  0. Exit")
        print("-" * 28)

        choice = input("Enter your choice: ").strip().lower()

        print("-" * 28)

        if choice == 'c' or choice == 'C':
            print(f"Current filename: {current_audio_filename}")
            new_filename = input(f"Enter new filename (must be in {INPUT_AUDIO_DIR}): ").strip()

            if not new_filename:
                print("No filename entered. Input audio remains unchanged.")
                continue

            potential_new_path = os.path.join(INPUT_AUDIO_DIR, new_filename)

            if os.path.exists(potential_new_path):
                current_audio_filename = new_filename
                print(f"Input audio file changed to: {current_audio_filename}")
            else:
                print(f"Error: File '{new_filename}' not found in {INPUT_AUDIO_DIR}.")
                print(f"Input audio file remains: {current_audio_filename}")

        elif choice == '0':
            print("Exiting client.")
            break

        elif choice == 't' or choice == 'T':
            LIVE_TRANSCRIPTION_STATUS = True if not LIVE_TRANSCRIPTION_STATUS else False
            var = "Activated" if LIVE_TRANSCRIPTION_STATUS else "Deactivated"
            print(f"Live Transcription is now {var}.")

        elif choice == 'h' or choice == 'H':
            USE_CONVERSATION_HISTORY = True if not USE_CONVERSATION_HISTORY else False
            var = "on" if USE_CONVERSATION_HISTORY else "off"
            if USE_PREDEFINED_CONVERSATION_HISTORY and USE_CONVERSATION_HISTORY:
                USE_PREDEFINED_CONVERSATION_HISTORY = False
                print(f"Predefined Conversation History was turned off.")
            print(f"Conversation History is now turned {var}.")

        elif choice == 'p' or choice == 'P':
            USE_PREDEFINED_CONVERSATION_HISTORY = True if not USE_PREDEFINED_CONVERSATION_HISTORY else False
            var = "on" if USE_PREDEFINED_CONVERSATION_HISTORY else "off"
            if USE_PREDEFINED_CONVERSATION_HISTORY and USE_CONVERSATION_HISTORY:
                USE_CONVERSATION_HISTORY = False
                print(f"Conversation History was turned off.")
            print(f"Predefined Conversation History is now turned {var}.")

        else:  # Handle numbered workflow options
            if not os.path.exists(test_audio):
                print(f"Error: Cannot run workflow. Input file not found: {test_audio}")
                print("Please change the input file using option 'C'.")
                continue

            try:
                choice_num = int(choice)

                # Execute Workflows
                output_basename = f"{os.path.splitext(current_audio_filename)[0]}"

                if choice_num == 1:
                    output_filename = f"{output_basename}_local_full.wav"
                    STT = LLM = TTS = "L"
                    await run_full_pipeline_locally(test_audio, output_filename=output_filename)

                elif choice_num == 2:
                    output_filename = f"{output_basename}_server_full.wav"
                    STT = LLM = TTS = "S"
                    await run_full_pipeline_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 3:
                    output_filename = f"{output_basename}_localSTT_serverLLMTTS.wav"
                    STT = "L"
                    LLM = TTS = "S"
                    await run_stt_locally_llm_tts_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 4:
                    output_filename = f"{output_basename}_localSTTLLM_serverTTS.wav"
                    STT = LLM = "L"
                    TTS = "S"
                    await run_stt_llm_locally_tts_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 5:
                    output_filename = f"{output_basename}_localSTTTTS_serverLLM.wav"
                    STT = TTS = "L"
                    LLM = "S"
                    await run_stt_tts_locally_llm_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 6:
                    output_filename = f"{output_basename}_localLLM_serverSTTTTS.wav"
                    LLM = "L"
                    STT = TTS = "S"
                    await run_llm_locally_stt_tts_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 7:
                    output_filename = f"{output_basename}_localLLMTTS_serverSTT.wav"
                    LLM = TTS = "L"
                    STT = "S"
                    await run_llm_tts_locally_stt_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 8:
                    output_filename = f"{output_basename}_localTTS_serverSTTLLM.wav"
                    TTS = "L"
                    STT = LLM = "S"
                    await run_tts_locally_stt_llm_on_server(test_audio, output_filename=output_filename)

                else:
                    print("Invalid choice number. Please enter a number from the menu.")

            except ValueError:
                print("Invalid input. Please enter a valid option (e.g., 1, 2, C, 0).")
            except Exception as e:
                print(f"\n!!! An unexpected error occurred during processing: {e} !!!")
                print("Returning to menu...")


if __name__ == "__main__":
    # Ensure output directory exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created client output directory: {OUTPUT_DIR}")

    # Ensure the input directory exists
    if not os.path.exists(INPUT_AUDIO_DIR):
        print(f"Error: Input audio directory not found: {INPUT_AUDIO_DIR}")
        print("Please create it and place audio files inside.")
        sys.exit(1)

    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            header = ['Index', 'Operation', 'Live Transcription', 'STT Model', 'LLM Model', 'TTS Model',
                      'Prompt', 'LLM Response', 'Total Time', 'Processing Time', 'STT Server',
                      'STT Client', 'LLM Server', 'LLM Client', 'TTS Server', 'TTS Client',
                      'Peak Memory Usage Client', 'Memory STT Client', 'Memory LLM Client', 'Memory TTS Client',
                      'Peak Memory Usage Server', 'Memory STT Server', 'Memory LLM Server', 'Memory TTS Server', ]
            writer.writerow(header)
        print(f"Created '{CSV_FILE}'.")

    try:
        asyncio.run(main_client())
    except KeyboardInterrupt:
        print("\nClient interrupted by user. Exiting.")
    finally:
        print("Client closed.")
