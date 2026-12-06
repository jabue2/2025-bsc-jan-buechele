# Implementing a privacy-friendly AI toy

This repository contains the implementation and evaluation of a privacy-friendly AI toy,
developed as part of a Bachelor's thesis project at the University of Basel's PET (Privacy Enhancing Technologies) group.

## Publication

This work contributed to the following peer-reviewed paper:

- Valentyna Pavliv, Luigj Lazri, Jan Büchele, and Isabel Wagner, *"Why Is the Sky Blue?" -- On the Feasibility of Privacy-Friendly Conversational LLM Smart Toys*, Computer Security. ESORICS 2025 International Workshops, Springer LNCS, 2026, pp. 49-65. [DOI: 10.1007/978-3-032-16089-8_4](https://doi.org/10.1007/978-3-032-16089-8_4)

## Project Overview

This project aims to create an AI-powered toy that prioritizes user privacy while providing interactive conversational capabilities. The implementation features a client-server architecture with speech-to-text, language model processing, and text-to-speech capabilities, all designed to run locally without sending data to external services.

## Repository Structure

- **code_directory/**: Contains all source code for the implementation
  - **server_code/**: Server-side implementation including pipeline processing
  - **client_code/**: Client-side implementation including pipeline processing
  - **analysis_scripts/**: Code for generating graphs from the thesis
- **data/**: Input data and collected metrics
- **results/**: Analysis results/graphs
- **thesis/**: LaTeX sources and PDF of the final thesis
- **presentation/**: Presentation materials
- **literature/**: Research papers referenced during thesis
- **notes/**: Meeting notes

## Description

This project implements a privacy-friendly AI toy, featuring voice interaction through local or hybrid processing. Unlike many commercial toys, which stream audio to cloud servers, this toy keeps sensitive data local by running speech-to-text (STT), language model (LLM), and text-to-speech (TTS) components on-device or on a self-hosted server.

Key features:
- Wake-word activation ("Hey Toy") for privacy-aware listening
- Local STT with Faster-Whisper
- LLM and TTS support via Ollama and Piper/Kokoro
- Fully local or hybrid (e.g., STT local, LLM/TTS remote) pipelines
- No external cloud services involved

This toy prioritizes child safety and privacy while maintaining conversational quality and responsiveness.

## Installation

### Prerequisites Server

- CUDA-compatible GPU
- NixOS (recommended, but not necessary)

#### Setup

1. Clone this repository
2. Use the `configuration.nix` file to prepare your system to download the necessary packages.
3. Start the `shell.nix` file using:
   ```
   nix-shell
   ```
   This will automatically download and prepare a python venv with all necessary libraries.
4. The system and run configurations can be edited in `code_directory/config.py`.

### Prerequisites Client

- Raspberry Pi 5 (can be something different, but system was tested with just this)
- Python 3.11

#### Setup

1. Clone this repository
2. Install dependencies:
   ```
   pip install -r code_directory/requirements.txt
   ```
3. The system and run configurations can be edited in `code_directory/config.py`.
4. Before the code can be run, a microphone needs to be connected to the system. In order for the code to work, a microphone that is capable of recording with **16,000 Hz** is needed. The `Device ID` of the microphone needs to be specified inside the `config.py` file.


## Usage
Starting the toy is quite simple. To initialize the client, the file `dataTransferClient.py` needs to be run. This can be done with:
```
.venv/bin/python -m code_directory.client_code.dataTransferClient
```
This starts the client application from which the system can now be defined.
First, **Live Transcription** can be turned on/off here, this enables the feature to continuously talk to the toy.
It can also be defined whether to turn on conversation history,
or if the predefined conversation history (this was used in thesis) should be used.

Now, after setting these options, it can be decided which pipeline should be run,
if the fully local one is selected, then the server does not need to be started.
If another one was selected though,
then the server needs to be started and the correct IP needs to be inside `config.py`.

For server setup the following command has to be run inside the nix shell:
```
python -m code_directory.server_code.dataTransferServer
```
The server is now started and everything will be done automatically.

Now the full toy can be used and tested.
In addition, every run is detailed inside a csv file, specified inside `config.py`.

## License
This project is licensed under the [BSD 3-clause license](https://opensource.org/license/bsd-3-clause/), allowing further development and use during public events through the University of Basel.

## Acknowledgments

- Valentyna Pavliv, Supervisor
- PET Group at the University of Basel
