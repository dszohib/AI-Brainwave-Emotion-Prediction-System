import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

from config import DATA_PATH, MODEL_PATH, ENCODER_PATH, REPORT_PATH
from preprocess import preprocess_data


def train_model():
    print("🧠 Training EEG Emotion Prediction Model...")

    df = pd.read_csv(DATA_PATH)

    df, encoder = preprocess_data(df)

    X = df.drop(["emotion", "emotion_encoded"], axis=1)
    y = df["emotion_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds, target_names=encoder.classes_)

    print("✅ Accuracy:", acc)
    print(report)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    with open(REPORT_PATH, "w") as f:
        f.write("AI EEG EMOTION PREDICTION REPORT\n")
        f.write("=================================\n\n")
        f.write(f"Accuracy: {acc}\n\n")
        f.write(report)

    print("✅ Model saved at:", MODEL_PATH)
    print("✅ Encoder saved at:", ENCODER_PATH)
    print("📌 Report saved at:", REPORT_PATH)


if __name__ == "__main__":
    train_model()
