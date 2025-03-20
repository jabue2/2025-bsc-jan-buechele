from kokoro import KPipeline
from IPython.display import display, Audio
import soundfile as sf

# 🇺🇸 'a' => American English, 🇬🇧 'b' => British English
# 🇯🇵 'j' => Japanese: pip install misaki[ja]
# 🇨🇳 'z' => Mandarin Chinese: pip install misaki[zh]
pipeline = KPipeline(lang_code='b') # <= make sure lang_code matches voice

# This text is for demonstration purposes only, unseen during training
text = ('A hash function takes an arbitrary long input string and it produces a random-looking '
                'fixed length output string. There are three main properties of a cryptographic hash '
                'function. Collision resistance, it should be difficult to generate two different '
                'inputs, whose hash value is the same. Pre-image resistance given a random hash '
                'value should be difficult to find an input string, whose hash is that value.')

# Generate, display, and save audio files in a loop.
generator = pipeline(
    text, voice='af_heart', # <= change voice here
    speed=1, split_pattern=r'\n+'
)

for i, (gs, ps, audio) in enumerate(generator):
    print(i)  # i => index
    print(gs) # gs => graphemes/text
    print(ps) # ps => phonemes
    #display(Audio(data=audio, rate=24000, autoplay=i==0))
    sf.write(f'{i}.wav', audio, 24000) # save each audio file