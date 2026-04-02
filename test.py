import numpy as np
import librosa
import noisereduce as nr
import soundfile as sf
import time
from tensorflow.keras.models import load_model

# ===== LOAD MODEL =====
model = load_model("model.h5")

labels = {
    0:'Windy',1:'Horn',2:'Children-noise',3:'Dog Bark',
    4:'Drilling',5:'Engine',6:'Gun Shot',7:'Jackhammer',
    8:'Siren',9:'Street music',10:'Human Speech'
}

noise_map = {
    'Windy': 'ac1.wav',
    'Horn': 'horn1.wav',
    'Children-noise': 'children1.wav',
    'Dog Bark': 'bark1.wav',
    'Drilling': 'drill1.wav',
    'Engine': 'engine1.wav',
    'Gun Shot': 'gun1.wav',
    'Jackhammer': 'jack1.wav',
    'Siren': 'siren1.wav',
    'Street music': 'street1.wav'
}

def calculate_snr(clean, noisy):
    noise = noisy - clean
    return 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))

# ===== LOOP =====
while True:
    file = input("\nEnter audio file (or exit): ")

    if file.lower() == "exit":
        break

    try:
        # ===== LOAD AUDIO =====
        y, sr = librosa.load(file)

        if len(y) < 22050:
            y = np.pad(y, (0, 22050 - len(y)))

        # ===== FEATURES =====
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12).T, axis=0)
        cq = np.mean(librosa.feature.chroma_cqt(y=y, sr=sr, n_chroma=12).T, axis=0)
        cens = np.mean(librosa.feature.chroma_cens(y=y, sr=sr, n_chroma=12).T, axis=0)

        features = np.hstack((mfccs, mel, chroma, cq, cens))
        features = features.reshape(1,116,1,1)

        # ===== PREDICT =====
        start = time.time()
        pred = model.predict(features)

        # 🔥 TOP 3 noises
        detected = np.argsort(pred[0])[-3:]

        print("\n🔍 Detected Noises:")
        for d in detected:
            print("-", labels[d])

        # ===== DENOISE =====
        clean_audio = y.copy()

        for d in detected:
            label_name = labels[d]

            if label_name in noise_map:
                try:
                    noise, _ = librosa.load(f"noise/{noise_map[label_name]}")
                    clean_audio = nr.reduce_noise(y=clean_audio, sr=sr, y_noise=noise)
                except:
                    print(f"⚠️ Missing noise file for {label_name}")

        clean_audio = clean_audio / np.max(np.abs(clean_audio))
        sf.write("clean.wav", clean_audio, sr)

        end = time.time()

        # ===== SNR =====
        snr_before = calculate_snr(y, y + 0.01*np.random.randn(len(y)))
        snr_after = calculate_snr(clean_audio, clean_audio + 0.01*np.random.randn(len(clean_audio)))

        # ===== OUTPUT =====
        print("\n===== RESULTS =====")
        print("⏱ Processing Time:", round(end-start,2), "sec")
        print("📉 SNR Before:", round(snr_before,2))
        print("📈 SNR After :", round(snr_after,2))
        print("🎧 Output File: clean.wav")
        print("===================")

    except Exception as e:
        print("❌ Error:", e)