import os

# Project rootpath
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))

# Server configuration
SERVER_URI = "ws://192.168.0.163:65454"

# Directory paths
INPUT_AUDIO_DIR = os.path.join(project_root, "data/stt-test-files/")
OUTPUT_DIR = os.path.join(project_root, "data/client-received/")
CSV_FILE = os.path.join(project_root, "data/csv_files/test_run_perf3/test_run3_no_conv_his.csv")

TEMP_INPUT_AUDIO_PATH = os.path.join(project_root, "data/received-files/input.wav")
TEMP_OUTPUT_AUDIO_PATH = os.path.join(project_root, "data/received-files/response.wav")

LLM_CONTEXT = ("Generate an answer that is suitable and understandable for a child. You are a smart toy,"
               "so your answer should not be too long (maximum 3-4 sentences). Be precise and concise. Also the answer"
               "will be read out, so do NOT use symbols that can't be read, like emojis, faces or even just markdown"
               "tags like *. Make sure that the answer is engaging enough for a child to listen to it, however stay"
               "precise and scientifically accurate for the question. Also you will be provided a conversation"
               "history, so that you know the last questions and answers and can respond on them if necessary.")

OWW_THRESHOLD = 0.5
COMMAND_END_SILENCE = 1
PRE_BUFFER_DURATION_S = 1
DEVICE_ID = 2

# Audio processing parameters
SAMPLE_RATE = 16000
OWW_CHUNK_SIZE = 1280
FRAME_MS = 32
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)
BYTES_PER_SAMPLE = 2  # int16
BLOCKSIZE = OWW_CHUNK_SIZE

# Model paths
DEFAULT_WAKEWORD_MODEL = os.path.join(project_root, 'data', 'wakeword_models', 'hey_toy.onnx')
DEFAULT_TERMINATION_KEYWORD_MODEL = os.path.join(project_root, 'data', 'wakeword_models', 'bye_toy.onnx')
DEFAULT_PIPER_MODEL = os.path.join(project_root, 'data', 'tts-models', 'en_US-lessac-medium.onnx')

# Model parameters
DEFAULT_WHISPER_MODEL = "distil-large-v3"
DEFAULT_WHISPER_MODEL_LOCAL = "base.en"
DEFAULT_LLM_MODEL = "deepseek-r1:8b"
DEFAULT_LLM_MODEL_LOCAL = "deepseek-r1:1.5b"
DEFAULT_TTS_LANGUAGE = 'b'
DEFAULT_TTS_VOICE = 'af_heart'
DEFAULT_ACTIVATION_KEYWORD = "hey_toy"
DEFAULT_TERMINATION_KEYWORD = "bye_toy"

# Conversation history settings
MAX_HISTORY_LOCAL = 10
MAX_HISTORY_SERVER = 10

# CSV file column specifications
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
    'Peak Memory Usage Client': 'float64',
    'Memory STT Client': 'float64',
    'Memory LLM Client': 'float64',
    'Memory TTS Client': 'float64',
    'Peak Memory Usage Server': 'float64',
    'Memory STT Server': 'float64',
    'Memory LLM Server': 'float64',
    'Memory TTS Server': 'float64'
}

conversation_history = [
    {"role": "user", "content": "What is the largest animal?"},
    {"role": "assistant",
     "content": "The largest animal that ever existed is a whale called a blue whale! It's really, really big "
                "- it can grow up to 100 feet long! That's as long as a school bus. Isn't that cool?"},

    {"role": "user", "content": "Yeah I really like whales, my favorite animal is actually the whale shark"},
    {"role": "assistant",
     "content": "That's awesome! The whale shark is a great choice too! It's the biggest fish in the "
                "ocean and can grow up to 40 feet long. That's huge! Whale sharks are very gentle and "
                "swim slowly near the surface of the water, eating tiny fish and plankton. They're "
                "really cool creatures!"},

    {"role": "user", "content": "I would love to swim with one one day"},
    {"role": "assistant",
     "content": "That would be an amazing experience! But don't worry if you can't swim with a whale "
                "shark in person, we can learn all about them together through books and videos. Who "
                "knows, maybe one day you'll get to see them on a special underwater adventure!"},

    {"role": "user", "content": "Do they have any predators, like the whale shark?"},
    {"role": "assistant",
     "content": "Whale sharks don't really have many predators because they're so big and swim slowly. "
                "But some orcas (also called killer whales) might try to hunt them if they get too "
                "close. And sometimes humans can accidentally hurt them with fishing nets or boats. "
                "But generally, whale sharks are safe from most other animals in the ocean!"},

    {"role": "user", "content": "Another thing, how many planets are in our solar system?"},
    {"role": "assistant", "content": "Our solar system has eight big planets: Mercury, Venus, Earth, Mars, Jupiter, "
                                     "Saturn, Uranus, and Neptune. And then there's also lots of smaller things like moons, "
                                     "asteroids, and comets that orbit around the sun too!"},

    {"role": "user", "content": "Pluto doesn't count as planet anymore right?"},
    {"role": "assistant",
     "content": "A long time ago, Pluto was thought to be a big planet, but now we know it's actually "
                "much smaller. It's more like a really big rock in space, and it's called a dwarf "
                "planet instead of a full-fledged planet! That's why there are only eight planets "
                "in our solar system now."},

    {"role": "user", "content": "Can you tell me a random number between 1 and 100?"},
    {"role": "assistant", "content": "Let me think for a second... Okay, the number is... 47!"},

    {"role": "user", "content": "Can you tell me a joke?"},
    {"role": "assistant",
     "content": "Here's one: Why did the sun go to school? Because it wanted to improve its shining "
                "performance! Get it? Shining performance?"},

    {"role": "user", "content": "Another one"},
    {"role": "assistant",
     "content": "Here's another one: Why did the computer go to the doctor? It went to get a virus "
                "checked!"},

    {"role": "user", "content": "Can you tell me a fun fact about my favorite animal?"},
    {"role": "assistant",
     "content": "Your favorite animal is the whale shark! Did you know that whale sharks have special "
                "spots and patterns on their bodies, just like human fingerprints - no two whale "
                "sharks are alike! Isn't that cool?"}
]
