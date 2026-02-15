import os
from generate_data import generate_eeg_emotion_data
from train_model import train_model
from predict_emotion import predict_emotions


def run_pipeline():
    print("🚀 Running AI Brainwave Emotion Prediction Pipeline...\n")

    if not os.path.exists("data/eeg_emotion_data.csv"):
        generate_eeg_emotion_data(rows=4000)

    train_model()
    predict_emotions()

    print("\n✅ Pipeline Completed Successfully!")


if __name__ == "__main__":
    run_pipeline()
