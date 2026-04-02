import streamlit as st
import librosa
import numpy as np
import soundfile as sf
import noisereduce as nr
import time
import matplotlib.pyplot as plt
import scipy.signal as signal
import sounddevice as sd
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

# ===== INIT SESSION =====
if "audio" not in st.session_state:
    st.session_state.audio = None
    st.session_state.sr = None

# ===== FUNCTIONS =====
def bandpass_filter(data, sr):
    low = 300 / (sr/2)
    high = 3400 / (sr/2)
    b, a = signal.butter(5, [low, high], btype='band')
    return signal.lfilter(b, a, data)

def calculate_snr(clean, noisy):
    noise = noisy - clean
    return 10 * np.log10(np.sum(clean**2) / np.sum(noise**2))

def calculate_mse(original, clean):
    return np.mean((original - clean)**2)

def extract_features(y, sr):
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12).T, axis=0)
    cq = np.mean(librosa.feature.chroma_cqt(y=y, sr=sr, n_chroma=12).T, axis=0)
    cens = np.mean(librosa.feature.chroma_cens(y=y, sr=sr, n_chroma=12).T, axis=0)

    features = np.hstack((mfccs, mel, chroma, cq, cens))
    return features.reshape(1,116,1,1)

# ===== UI =====
st.set_page_config(page_title="AI Audio Denoiser", layout="centered")
st.title("🔊 AI Audio Noise Reduction System")

option = st.radio("Choose Input Mode:", ["Upload Audio", "Record from Microphone"])

# ===== UPLOAD =====
if option == "Upload Audio":
    uploaded_file = st.file_uploader("Upload Audio", type=["wav","flac"])

    if uploaded_file:
        y, sr = librosa.load(uploaded_file)
        st.session_state.audio = y
        st.session_state.sr = sr
        st.audio(uploaded_file)

# ===== RECORD =====
elif option == "Record from Microphone":
    if st.button("🎤 Record 3 seconds"):
        fs = 16000
        recording = sd.rec(int(3 * fs), samplerate=fs, channels=1)
        sd.wait()

        y = recording.flatten()
        st.session_state.audio = y
        st.session_state.sr = fs

        sf.write("mic.wav", y, fs)
        st.audio("mic.wav")

# ===== PROCESS =====
if st.session_state.audio is not None:

    y = st.session_state.audio
    sr = st.session_state.sr

    if len(y) < 22050:
        y = np.pad(y, (0, 22050 - len(y)))

    features = extract_features(y, sr)

    if st.button("🚀 Process Audio"):

        start = time.time()

        pred = model.predict(features)
        detected = np.argsort(pred[0])[-3:]

        # ===== SHOW DETECTION =====
        st.subheader("🔍 Detected Noises")
        for d in detected:
            st.write(f"{labels[d]} → {round(pred[0][d]*100,2)}%")

        # ===== DENOISING =====
        clean_audio = y.copy()

        for d in detected:
            label_name = labels[d]

            if label_name == "Human Speech":
                st.write("🎤 Speech enhancement applied")
                clean_audio = nr.reduce_noise(y=clean_audio, sr=sr, prop_decrease=1.0)
                clean_audio = bandpass_filter(clean_audio, sr)

            elif label_name in noise_map:
                try:
                    noise, _ = librosa.load(f"noise/{noise_map[label_name]}")
                    clean_audio = nr.reduce_noise(y=clean_audio, sr=sr, y_noise=noise)
                except:
                    st.warning(f"Missing noise file for {label_name}")

        clean_audio = clean_audio / np.max(np.abs(clean_audio))
        sf.write("clean.wav", clean_audio, sr)

        end = time.time()

        # ===== METRICS =====
        snr_before = calculate_snr(y, y + 0.01*np.random.randn(len(y)))
        snr_after = calculate_snr(clean_audio, clean_audio + 0.01*np.random.randn(len(clean_audio)))
        mse = calculate_mse(y, clean_audio)

        st.subheader("📊 Metrics")

        col1, col2, col3 = st.columns(3)
        col1.metric("⏱ Time", f"{round(end-start,2)} sec")
        col2.metric("📈 SNR After", round(snr_after,2))
        col3.metric("📉 MSE", round(mse,5))

        # ===== AUDIO OUTPUT =====
        st.subheader("🎧 Cleaned Audio")
        st.audio("clean.wav")

        # ===== GRAPH =====
        st.subheader("📈 Waveform Comparison")

        fig, ax = plt.subplots()
        ax.plot(y, label="Original", alpha=0.6)
        ax.plot(clean_audio, label="Cleaned", alpha=0.6)
        ax.legend()
        st.pyplot(fig)