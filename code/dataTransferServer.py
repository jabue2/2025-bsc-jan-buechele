import asyncio
import websockets
import json
import time
import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from code.pipeline import fastWhisper, llm, kokoro

async def process_audio(data, use_STT, use_LLM, use_TTS):
    start = time.time()

    whisperModelSize = "distil-large-v3"
    llmModel = "llama3.1:8b"
    ttsLanguage = 'b'
    ttsVoice = 'af_heart'
    if use_STT:
        print(f"Received audio ({len(data)} bytes). Processing...")

        # Save the received audio as a valid WAV file
        audio_file_path = "../data/received-files/input.wav"
        with open(audio_file_path, "wb") as f:
            f.write(data)

        transcription = fastWhisper(whisperModelSize, audio_file_path)

        end = time.time()
        lengthSTT = end - start
        start = time.time()

        if use_LLM:
            llmResponse = llm(llmModel, transcription)

            end = time.time()
            lengthLLM = end - start
            start = time.time()

            if use_TTS:
                kokoroResponse = kokoro(ttsLanguage, ttsVoice, llmResponse)

                end = time.time()
                lengthTTS = end - start
                lengthTotal = lengthSTT + lengthLLM + lengthTTS

                print("STT:", lengthSTT, "s, LLM:", lengthLLM, "s, TTS:", lengthTTS, "s, Total:", lengthTotal, "s")

                return kokoroResponse
    elif use_LLM:
        print(f"Received transcribed audio ({data}). Processing...")
        llmResponse = llm(llmModel, data)
        if use_TTS:
            kokoroResponse = kokoro(ttsLanguage, ttsVoice, llmResponse)
            return kokoroResponse
    elif use_TTS:
        print(f"Received llm response ({data}). Processing...")
        kokoroResponse = kokoro(ttsLanguage, ttsVoice, data)
        return kokoroResponse

    return None


async def audio_server(websocket):
    async for message in websocket:
        if isinstance(message, bytes):
            response_audio = await process_audio(message, True, True, True)
            with open(response_audio, "rb") as f:
                audio_data = f.read()

            # Send response header
            header = json.dumps({
                "type": "audio_response",
                "format": "wav",
                "sample_rate": 24000,
                "length_ms": len(audio_data)  # Just an example
            })
            await websocket.send(header)

            # Send audio
            await websocket.send(audio_data)
        else:
            metadata = json.loads(message)
            print("Metadata received:", metadata)


async def main():
    async with websockets.serve(audio_server, "0.0.0.0", 65454, max_size=10 * 1024 * 1024):
        print("Server listening on ws://192.168.0.163:65454")
        await asyncio.Future()


asyncio.run(main())
