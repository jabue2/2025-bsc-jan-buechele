import os

# Works pretty great so far, but not so fast (around 10 seconds for generating output)

inputString = ('Hello, I am Jan, and I am doing my bachelor thesis on building a AI toy '
               'on a Raspberry Pi.')

inputString2 = ('A hash function takes an arbitrary long input string and it produces a random-looking '
                'fixed length output string. There are three main properties of a cryptographic hash '
                'function. Collision resistance, it should be difficult to generate two different '
                'inputs, whose hash value is the same. Pre-image resistance given a random hash '
                'value should be difficult to find an input string, whose hash is that value.')

model = 'en_US-lessac-medium'

os.system(f"echo {inputString2} | .venv/bin/piper --model {model} "
          "--output_file data/tts-output/test30.wav --download_dir data/tts-models "
          "--data_dir data/tts-models ")
