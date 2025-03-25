import asyncio
import websockets
import json
import soundfile as sf

async def send_audio(uri, audio_path):
    async with websockets.connect(uri) as websocket:
        # Read audio
        with open(audio_path, "rb") as f:
            audio_data = f.read()

        # Send metadata first
        header = json.dumps({
            "type": "audio_upload",
            "format": "wav",
            "sample_rate": "44000",
            "channels": 1,
            "length_ms": 15000,
            "use_STT": True,
            "use_LLM": True,
            "use_TTS": True
        })
        await websocket.send(header)

        # Send binary audio data
        await websocket.send(audio_data)

        # Receive response metadata
        response_header = json.loads(await websocket.recv())
        print("Received response header:", response_header)

        # Receive binary audio response
        response_audio = await websocket.recv()
        #with open("response.wav", "wb") as f:
            #f.write(response_audio)
        sf.write('data/tts-output/output.wav', response_audio, 24000)
        print("Received synthesized audio saved.")


asyncio.run(send_audio("ws://<laptop-ip-address>:8765", "data/stt-test-files/prompt1.wav"))
