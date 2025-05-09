# Disclaimer: Partly created with the help of Gemini AI
import asyncio
import csv
import json
import os
import sys
import time

import openwakeword
import soundfile as sf
import sounddevice as sd
import pandas as pd
import websockets

# Configuration
SERVER_URI = "ws://192.168.178.48:65454"
# SERVER_URI = "ws://172.20.10.11:65454"
# SERVER_URI = "ws://127.0.0.1:65454"
INPUT_AUDIO_DIR = "../../data/stt-test-files/"
OUTPUT_DIR = "../../data/client-received/"
CSV_FILE = "../../data/csv_files/test_run2_no_conv_his.csv.csv"

LIVE_TRANSCRIPTION_STATUS = False

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Needed for import of functions from pipelineCodePi.py
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pipelineCodePi import fastWhisper, llm, piper, localLiveTranscriptionOWW, serverLiveTranscriptionOWW

from code.server_code.pipelineCodeLaptop import kokoro

# Default Model Parameters
DEFAULT_WHISPER_MODEL = "distil-large-v3"
DEFAULT_WHISPER_MODEL_LOCAL = "base.en"
DEFAULT_LLM_MODEL = "llama3.1:8b"
DEFAULT_LLM_MODEL_LOCAL = "gemma3:1b"
DEFAULT_TTS_LANGUAGE = 'b'
DEFAULT_TTS_VOICE = 'af_heart'
DEFAULT_PIPER_MODEL = os.path.join(project_root, 'data', 'tts-models', 'en_US-lessac-medium.onnx')
DEFAULT_WAKEWORD_MODEL = os.path.join(project_root, 'data', 'wakeword_models', 'hey_toy.onnx')
DEFAULT_TERMINATION_KEYWORD_MODEL = os.path.join(project_root, 'data', 'wakeword_models', 'bye_toy.onnx')
DEFAULT_ACTIVATION_KEYWORD = "hey_toy"
DEFAULT_TERMINATION_KEYWORD = "bye_toy"
MAX_HISTORY_LOCAL = 10
MAX_HISTORY_SERVER = 10

# conversation_history = []

conversation_history = [
    {"role": "user",      "content": "What is the largest animal?"},
    {"role": "assistant", "content": "The largest animal that ever existed is a whale called a blue whale! It's really, really big "
                                     "- it can grow up to 100 feet long! That's as long as a school bus. Isn't that cool?"},

    {"role": "user",      "content": "Yeah I really like whales, my favorite animal is actually the whale shark"},
    {"role": "assistant", "content": "That's awesome! The whale shark is a great choice too! It's the biggest fish in the "
                                     "ocean and can grow up to 40 feet long. That's huge! Whale sharks are very gentle and "
                                     "swim slowly near the surface of the water, eating tiny fish and plankton. They're "
                                     "really cool creatures!"},

    {"role": "user",      "content": "I would love to swim with one one day"},
    {"role": "assistant", "content": "That would be an amazing experience! But don't worry if you can't swim with a whale "
                                     "shark in person, we can learn all about them together through books and videos. Who "
                                     "knows, maybe one day you'll get to see them on a special underwater adventure!"},

    {"role": "user",      "content": "Do they have any predators, like the whale shark?"},
    {"role": "assistant", "content": "Whale sharks don't really have many predators because they're so big and swim slowly. "
                                     "But some orcas (also called killer whales) might try to hunt them if they get too "
                                     "close. And sometimes humans can accidentally hurt them with fishing nets or boats. "
                                     "But generally, whale sharks are safe from most other animals in the ocean!"},

    {"role": "user",      "content": "Another thing, how many planets are in our solar system?"},
    {"role": "assistant", "content": "Our solar system has eight big planets: Mercury, Venus, Earth, Mars, Jupiter, "
                                     "Saturn, Uranus, and Neptune. And then there's also lots of smaller things like moons, "
                                     "asteroids, and comets that orbit around the sun too!"},

    {"role": "user",      "content": "Pluto doesn't count as planet anymore right?"},
    {"role": "assistant", "content": "A long time ago, Pluto was thought to be a big planet, but now we know it's actually "
                                     "much smaller. It's more like a really big rock in space, and it's called a dwarf "
                                     "planet instead of a full-fledged planet! That's why there are only eight planets "
                                     "in our solar system now."},

    {"role": "user",      "content": "Can you tell me a random number between 1 and 100?"},
    {"role": "assistant", "content": "Let me think for a second... Okay, the number is... 47!"},

    {"role": "user",      "content": "Can you tell me a joke?"},
    {"role": "assistant", "content": "Here's one: Why did the sun go to school? Because it wanted to improve its shining "
                                     "performance! Get it? Shining performance?"},

    {"role": "user",      "content": "Another one"},
    {"role": "assistant", "content": "Here's another one: Why did the computer go to the doctor? It went to get a virus "
                                     "checked!"},

    {"role": "user",      "content": "Can you tell me a fun fact about my favorite animal?"},
    {"role": "assistant", "content": "Your favorite animal is the whale shark! Did you know that whale sharks have special "
                                     "spots and patterns on their bodies, just like human fingerprints - no two whale "
                                     "sharks are alike! Isn't that cool?"}
]


# Type declarations for csv file
dtype_spec = {
    'Index': 'int64',
    'Operation': 'string',
    'Live Transcription': 'string',
    'STT Model': 'string',
    'LLM Model': 'string',
    'TTS Model': 'string',
    'Prompt': 'string',
    'LLM Response': 'string',
    'Total Time': 'float64',
    'Processing Time': 'float64',
    'STT Server': 'float64',
    'STT Client': 'float64',
    'LLM Server': 'float64',
    'LLM Client': 'float64',
    'TTS Server': 'float64',
    'TTS Client': 'float64',
}


# Connects to server, sends request, receives response.
async def communicate_with_server(uri, input_data, input_type, output_type, operation, audio_metadata=None,
                                  model_params=None):
    global conversation_history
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
            "conversation_history": conversation_history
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
        addToCSVServer(response_metadata)
        new_conversation_history = response_metadata.get("conversation_history")
        if new_conversation_history:
            #conversation_history = new_conversation_history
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
    global conversation_history
    llm_start = time.time()
    print("Running local LLM...")
    llm_response = llm(DEFAULT_LLM_MODEL_LOCAL, transcription, conversation_history)
    llm_response_cleaned = ' '.join(llm_response.splitlines())

    #conversation_history.append({'role': 'user', 'content': transcription})
    #conversation_history.append({'role': 'assistant', 'content': llm_response})

    if len(conversation_history) > MAX_HISTORY_LOCAL * 2:
        conversation_history = conversation_history[-(MAX_HISTORY_LOCAL * 2):]

    llm_time = time.time() - llm_start
    addToCSVClient("llm", llm_response_cleaned, llm_time)
    print(f"Local LLM finished in {llm_time:.2f}s.")
    return llm_response_cleaned


# Runs local TTS
def localTTS(llm_response, output_filename):
    tts_start = time.time()
    print("Running Local TTS...")
    # tts_audio_output = piper(DEFAULT_PIPER_MODEL, llm_response, OUTPUT_DIR, output_filename)
    tts_audio_output = kokoro(DEFAULT_TTS_LANGUAGE, DEFAULT_TTS_VOICE, llm_response)
    tts_time = time.time() - tts_start
    addToCSVClient("tts", "", tts_time)
    print(f"Local TTS finished in {tts_time:.2f}s. Saved output in {tts_audio_output}")
    return tts_audio_output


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
    sd.play(data, fs)
    sd.wait()
    print("Playback finished.")


# Creates a new entry in the csv file for the current operation
def newCSVEntry(operation, live_transcription, stt_model, llm_model, tts_model):
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    next_index = 1
    if not df.empty:
        next_index = df['Index'].max() + 1
    new_row_df = pd.DataFrame([[next_index, operation, live_transcription, stt_model,
                                llm_model, tts_model, " ", " ", 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0]],
                              columns=df.columns)
    df_combined = pd.concat([df, new_row_df], ignore_index=True)
    df_combined.to_csv(CSV_FILE, index=False)


# Adds information into the csv file from the server processes
def addToCSVServer(response_metadata):
    prompt = response_metadata["prompt"]
    llm_response = response_metadata["llm_response"]
    perf_times = response_metadata["perf_times"]
    processing_time_sec = response_metadata["processing_time_sec"]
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
    if 'tts' in perf_times:
        tts_time = perf_times['tts']
        df.loc[df['Index'] == index, 'TTS Server'] = round(tts_time, 2)
    scalar_value = current_time.iloc[0]
    current_time_float = float(scalar_value)
    current_time_float += processing_time_sec
    df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
    df.to_csv(CSV_FILE, index=False)


# Adds information into the csv file from the client processes
def addToCSVClient(operation, text, time_taken):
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
    elif operation == "llm":
        df.loc[df['Index'] == index, 'LLM Response'] = text
        df.loc[df['Index'] == index, 'LLM Client'] = round(time_taken, 2)
        current_time = df.loc[df['Index'] == index, 'Processing Time']
        scalar_value = current_time.iloc[0]
        current_time_float = float(scalar_value)
        current_time_float += time_taken
        df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
    elif operation == "tts":
        df.loc[df['Index'] == index, 'TTS Client'] = round(time_taken, 2)
        current_time = df.loc[df['Index'] == index, 'Processing Time']
        scalar_value = current_time.iloc[0]
        current_time_float = float(scalar_value)
        current_time_float += time_taken
        df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
    df.to_csv(CSV_FILE, index=False)


# Adds total processing time into the csv file
def addTotalTimeToCSV(total_time):
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    index = df['Index'].max()
    df.loc[df['Index'] == index, 'Total Time'] = round(total_time, 2)
    df.to_csv(CSV_FILE, index=False)


# Adds run info to the csv file when transcription is happening on the server
def addToCSVServerTranscription(prompt, time_taken):
    df = pd.read_csv(CSV_FILE, dtype=dtype_spec)
    index = df['Index'].max()
    df.loc[df['Index'] == index, 'Prompt'] = prompt
    df.loc[df['Index'] == index, 'STT Server'] = round(time_taken, 2)
    current_time = df.loc[df['Index'] == index, 'Processing Time']
    scalar_value = current_time.iloc[0]
    current_time_float = float(scalar_value)
    current_time_float += time_taken
    df.loc[df['Index'] == index, 'Processing Time'] = round(current_time_float, 2)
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
            listen_result, time_to_return, time_sent = await serverLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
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
            addToCSVServerTranscription(listen_result, time_to_return)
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


# Runs STT locally, sends text to server for LLM->TTS, receives audio.
async def run_stt_locally_llm_tts_on_server(audio_path, output_filename="localSTT_serverLLMTTS_output.wav"):
    global conversation_history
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
                transcription, time_to_return = localLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
                                                                          DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                                          DEFAULT_WHISPER_MODEL_LOCAL,
                                                                          DEFAULT_ACTIVATION_KEYWORD,
                                                                          DEFAULT_TERMINATION_KEYWORD)
                if transcription is None: break

                start_time = time.time()
                newCSVEntry("STTL LLMS TTSS", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
                addToCSVClient("stt", transcription, time_to_return)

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


# Runs STT and LLM locally, sends text to server for TTS, receives audio.
async def run_stt_llm_locally_tts_on_server(audio_path, output_filename="localSTTLLM_serverTTS_output.wav"):
    global conversation_history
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
                transcription, time_to_return = localLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
                                                                          DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                                          DEFAULT_WHISPER_MODEL_LOCAL,
                                                                          DEFAULT_ACTIVATION_KEYWORD,
                                                                          DEFAULT_TERMINATION_KEYWORD)
                if transcription is None: break

                start_time = time.time()
                newCSVEntry("STTL LLML TTSS", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
                addToCSVClient("stt", transcription, time_to_return)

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
            listen_result, time_to_return, time_sent = await serverLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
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
            newCSVEntry("STTS LLMS TTSL", True, DEFAULT_WHISPER_MODEL,
                        DEFAULT_LLM_MODEL, DEFAULT_PIPER_MODEL)
            addToCSVServerTranscription(listen_result, time_to_return)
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


# Runs STT and TTS locally, sends text to server for LLM, receives text.
async def run_stt_tts_locally_llm_on_server(audio_path, output_filename="localSTTTTS_serverLLM_output.wav"):
    global conversation_history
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
                transcription, time_to_return = localLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
                                                                          DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                                          DEFAULT_WHISPER_MODEL_LOCAL,
                                                                          DEFAULT_ACTIVATION_KEYWORD,
                                                                          DEFAULT_TERMINATION_KEYWORD)
                if transcription is None: break

                start_time = time.time()
                newCSVEntry("STTL LLMS TTSL", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL, DEFAULT_PIPER_MODEL)
                addToCSVClient("stt", transcription, time_to_return)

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
                listen_result, time_to_return, time_sent = await serverLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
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
                newCSVEntry("STTS LLML TTSL", True, DEFAULT_WHISPER_MODEL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_PIPER_MODEL)
                addToCSVServerTranscription(listen_result, time_to_return)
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
                listen_result, time_to_return, time_sent = await serverLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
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
                newCSVEntry("STTS LLML TTSS", True, DEFAULT_WHISPER_MODEL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_TTS_LANGUAGE + "&" + DEFAULT_TTS_VOICE)
                addToCSVServerTranscription(listen_result, time_to_return)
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


# Runs the full pipeline locally.
async def run_full_pipeline_locally(audio_path, output_filename="local_full.wav"):
    global conversation_history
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
                transcription, time_to_return = localLiveTranscriptionOWW(DEFAULT_WAKEWORD_MODEL,
                                                                          DEFAULT_TERMINATION_KEYWORD_MODEL,
                                                                          DEFAULT_WHISPER_MODEL_LOCAL,
                                                                          DEFAULT_ACTIVATION_KEYWORD,
                                                                          DEFAULT_TERMINATION_KEYWORD)
                if transcription is None: break
                start_time = time.time()
                newCSVEntry("STTL LLML TTSL", True, DEFAULT_WHISPER_MODEL_LOCAL,
                            DEFAULT_LLM_MODEL_LOCAL, DEFAULT_PIPER_MODEL)
                addToCSVClient("stt", transcription, time_to_return)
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


async def main_client():
    # Configuration
    global LIVE_TRANSCRIPTION_STATUS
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
        print(f"Live Transcription Status: {var}")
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
        print("  0. Exit")
        print("-" * 28)

        choice = input("Enter your choice: ").strip().lower()

        print("-" * 28)

        if choice == 'c':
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

        elif choice == 't':
            LIVE_TRANSCRIPTION_STATUS = True if not LIVE_TRANSCRIPTION_STATUS else False
            var = "Activated" if LIVE_TRANSCRIPTION_STATUS else "Deactivated"
            print(f"Live Transcription is now {var}.")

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
                    await run_full_pipeline_locally(test_audio, output_filename=output_filename)

                elif choice_num == 2:
                    output_filename = f"{output_basename}_server_full.wav"
                    await run_full_pipeline_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 3:
                    output_filename = f"{output_basename}_localSTT_serverLLMTTS.wav"
                    await run_stt_locally_llm_tts_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 4:
                    output_filename = f"{output_basename}_localSTTLLM_serverTTS.wav"
                    await run_stt_llm_locally_tts_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 5:
                    output_filename = f"{output_basename}_localSTTTTS_serverLLM.wav"
                    await run_stt_tts_locally_llm_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 6:
                    output_filename = f"{output_basename}_localLLM_serverSTTTTS.wav"
                    await run_llm_locally_stt_tts_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 7:
                    output_filename = f"{output_basename}_localLLMTTS_serverSTT.wav"
                    await run_llm_tts_locally_stt_on_server(test_audio, output_filename=output_filename)

                elif choice_num == 8:
                    output_filename = f"{output_basename}_localTTS_serverSTTLLM.wav"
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
                      'STT Client', 'LLM Server', 'LLM Client', 'TTS Server', 'TTS Client']
            writer.writerow(header)
        print(f"Created '{CSV_FILE}'.")

    try:
        asyncio.run(main_client())
    except KeyboardInterrupt:
        print("\nClient interrupted by user. Exiting.")
    finally:
        print("Client closed.")
