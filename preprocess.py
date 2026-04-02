import pandas as pd
import numpy as np
import os
from tqdm import tqdm
import librosa
import soundfile as sf
import noisereduce as nr

# 📁 Paths
CSV_PATH = "compressed_dataset/UrbanSound8K.csv"
AUDIO_PATH = "sample_dataset/"
OUTPUT_PATH = "processed_audio/"

# 🔧 Create output folder
os.makedirs(OUTPUT_PATH, exist_ok=True)

# 📊 Load CSV
data = pd.read_csv(CSV_PATH)

# 🎯 Function to denoise audio
def denoise_audio(audio, sr):
    noise_part = audio[0:int(0.5 * sr)]  # first 0.5 sec noise
    reduced = nr.reduce_noise(y=audio, sr=sr, y_noise=noise_part)
    return reduced

# 🔁 Loop through dataset
for i in tqdm(range(len(data))):
    
    # 🚫 Skip bad rows
    if pd.isna(data.iloc[i]["slice_file_name"]) or pd.isna(data.iloc[i]["classID"]):
        continue
    
    file_name = data.iloc[i]["slice_file_name"]
    fold = data.iloc[i]["fold"]
    label = int(data.iloc[i]["classID"])

    file_path = os.path.join(AUDIO_PATH, f"fold{fold}", file_name)

    # 🚫 Skip if file missing
    if not os.path.exists(file_path):
        continue

    try:
        # 🎧 Load audio
        audio, sr = librosa.load(file_path, sr=None)

        # 🔇 Denoise
        clean_audio = denoise_audio(audio, sr)

        # 💾 Save processed file
        output_file = os.path.join(OUTPUT_PATH, file_name)
        sf.write(output_file, clean_audio, sr)

    except Exception as e:
        print(f"Error processing {file_name}: {e}")

print("✅ Preprocessing Completed Successfully!")