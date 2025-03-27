import asyncio
import websockets
import json
import soundfile as sf
import time

async def send_audio(uri, audio_path):
    start = time.time()
    async with websockets.connect(uri, max_size=10*1024*1024) as websocket:
        # Read audio
        with open(audio_path, "rb") as f:
            audio_data = f.read()

        # Send metadata first
        header = json.dumps({
            "type": "audio_upload",
            "format": "wav",
            "sample_rate": "44000",
            "channels": 2,
            "length_ms": audio_data.__len__,
            "use_STT": True,
            "use_LLM": True,
            "use_TTS": True
        })
        await websocket.send(header)

        # Send binary audio data
        print("Sent audio data.")
        await websocket.send(audio_data)

        # Receive response metadata
        response_header = json.loads(await websocket.recv())
        print("Received response header:", response_header)

        # Receive binary audio response
        response_audio = await websocket.recv()
        with open("../data/received-files/response.wav", "wb") as f:
            f.write(response_audio)
        print("Received synthesized audio saved.")
        end = time.time()
        lengthTransfer = end - start
        print("Transfer took ", lengthTransfer, "s.")


asyncio.run(send_audio("ws://0.0.0.0:8765", "../data/stt-test-files/prompt1.wav"))
