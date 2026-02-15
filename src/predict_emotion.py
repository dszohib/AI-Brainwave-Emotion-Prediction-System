import pandas as pd
import joblib

from config import DATA_PATH, MODEL_PATH, ENCODER_PATH, PREDICTION_OUTPUT


def predict_emotions():
    print("📌 Loading model + encoder...")

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    df = pd.read_csv(DATA_PATH)

    X = df.drop("emotion", axis=1)

    preds = model.predict(X)
    pred_labels = encoder.inverse_transform(preds)

    df["predicted_emotion"] = pred_labels

    df.to_csv(PREDICTION_OUTPUT, index=False)

    print("✅ Predictions saved at:", PREDICTION_OUTPUT)
    print(df[["emotion", "predicted_emotion"]].head(10))


if __name__ == "__main__":
    predict_emotions()
