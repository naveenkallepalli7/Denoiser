#!/bin/bash
# Wrapper script to run denoiser inference easily
# Usage: ./denoise.sh /path/to/audio_file

if [ -z "$1" ]; then
    echo "Usage: $0 <path_to_audio_file>"
    exit 1
fi

.venv/bin/python test.py "$1"
