import os

# Works better than expected, although answers do take some time, especially more
# complex ones. However for Q&A and simple tasks, this runs quite well!

# 1.5b version works and takes around 3GB, however 7b/8b versions require around 6GB,
# which is almost the whole available RAM and performance with that is terrible on
# the Pi, so only 1.5b version usable on Pi.

# New model Gemma 3 just came out and its 1b model performs surprisingly well on the Pi.

# os.system("ollama run deepseek-r1:1.5b")
os.system("ollama run gemma3:1b")
