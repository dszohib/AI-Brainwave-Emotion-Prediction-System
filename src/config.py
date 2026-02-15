import os

DATA_PATH = "data/eeg_emotion_data.csv"

MODEL_PATH = "models/emotion_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

PREDICTION_OUTPUT = "outputs/emotion_predictions.csv"
REPORT_PATH = "outputs/evaluation_report.txt"

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
