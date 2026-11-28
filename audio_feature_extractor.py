import os
import numpy as np
import tensorflow_hub as hub
import librosa

def extract_yamnet_features(audio_path):
    # Load YAMNet model from TensorFlow Hub
    yamnet_model = hub.load('https://tfhub.dev/google/yamnet/1')

    # Load and preprocess audio with librosa
    waveform, sr = librosa.load(audio_path, sr=16000)
    waveform = waveform.astype(np.float32)

    # Run the model
    scores, embeddings, spectrogram = yamnet_model(waveform)

    # embeddings: [N, 1024], where N is number of frames (~1 per 0.96s)
    return embeddings.numpy()

def save_features(features, filename, directory="audio_features/"):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    np.save(path, features)
    print(f"Saved to {path}")

if __name__ == "__main__":
    # Example paths
    audio_path = "sample.wav"
    output_feature_path = "utt_001_yamnet.npy"

    # Extract & save
    features = extract_yamnet_features(audio_path)
    save_features(features, output_feature_path)

    print("Feature shape:", features.shape)  # e.g., (N, 1024)
