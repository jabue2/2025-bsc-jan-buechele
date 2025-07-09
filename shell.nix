{ pkgs ? import (fetchTarball "https://github.com/NixOS/nixpkgs/archive/cf8cc1201be8bc71b7cbbbdaf349b22f4f99c7ae.tar.gz") {} }:

pkgs.mkShell {
  packages = [
    pkgs.python310
    pkgs.python3Packages.virtualenv
    pkgs.cudaPackages.cudnn
  ];

  # Setze die dynamische Loader-Konfiguration
  NIX_LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
    pkgs.cudaPackages.cudnn.lib
  ];
  NIX_LD = pkgs.lib.fileContents "${pkgs.stdenv.cc}/nix-support/dynamic-linker";

  shellHook = ''
    # Exportiere LD_LIBRARY_PATH
    export LD_LIBRARY_PATH=$NIX_LD_LIBRARY_PATH:/run/opengl-driver/lib

    # Erstelle die virtuelle Umgebung, falls sie nicht existiert
    if [ ! -d ".venv" ]; then
      ${pkgs.python310}/bin/python3 -m venv .venv
    fi

    # Aktiviere die virtuelle Umgebung
    source .venv/bin/activate

    # Installiere Python Pakete
    pip install --upgrade pip
    pip install ctranslate2==4.4.0 ollama==0.5.1 kokoro==0.9.4 misaki==0.9.4 soundfile==0.13.1 IPython faster-whisper==1.1.1 websockets==15.0.1 pydub==0.25.1 silero-vad==5.1.2 pynvml==12.0.0 psutil
  '';
}