# Audio Noise Reduction System

## Features
- Noise Classification (10 types)
- Noise Reduction using NoiseReduce
- SNR Improvement Calculation
- Real-time Audio Testing

## Steps to Run

### 1. Preprocess Dataset
python preprocess.py

### 2. Train Model
python train.py

### 3. Test Audio
python test.py

## Output
- clean.wav → denoised audio

## Technologies
- Python
- TensorFlow / Keras
- Librosa
- NoiseReduce