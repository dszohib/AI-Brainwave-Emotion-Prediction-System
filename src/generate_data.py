import pandas as pd
import numpy as np
import random
from config import DATA_PATH


def generate_eeg_emotion_data(rows=4000):
    print("🧠 Generating Synthetic EEG Emotion Dataset...")

    emotions = ["HAPPY", "SAD", "STRESS", "CALM"]

    data = []

    for _ in range(rows):
        emotion = random.choice(emotions)

        # EEG frequency bands (in microvolts)
        delta = np.random.uniform(10, 50)
        theta = np.random.uniform(5, 30)
        alpha = np.random.uniform(5, 40)
        beta = np.random.uniform(5, 35)
        gamma = np.random.uniform(2, 25)

        # Modify based on emotion pattern
        if emotion == "HAPPY":
            alpha += np.random.uniform(5, 15)
            gamma += np.random.uniform(3, 10)
            beta += np.random.uniform(2, 8)

        elif emotion == "SAD":
            delta += np.random.uniform(10, 20)
            theta += np.random.uniform(5, 10)
            alpha -= np.random.uniform(1, 5)

        elif emotion == "STRESS":
            beta += np.random.uniform(10, 20)
            gamma += np.random.uniform(5, 12)
            alpha -= np.random.uniform(2, 8)

        elif emotion == "CALM":
            alpha += np.random.uniform(10, 20)
            beta -= np.random.uniform(2, 8)
            gamma -= np.random.uniform(1, 5)

        # Additional physiological signals
        heart_rate = np.random.uniform(60, 120)
        skin_conductance = np.random.uniform(0.5, 5.0)

        if emotion == "STRESS":
            heart_rate += np.random.uniform(10, 25)
            skin_conductance += np.random.uniform(1.0, 2.5)

        if emotion == "CALM":
            heart_rate -= np.random.uniform(5, 15)
            skin_conductance -= np.random.uniform(0.2, 1.0)

        data.append([
            round(delta, 2),
            round(theta, 2),
            round(alpha, 2),
            round(beta, 2),
            round(gamma, 2),
            round(heart_rate, 2),
            round(skin_conductance, 2),
            emotion
        ])

    df = pd.DataFrame(data, columns=[
        "delta", "theta", "alpha", "beta", "gamma",
        "heart_rate", "skin_conductance", "emotion"
    ])

    df.to_csv(DATA_PATH, index=False)
    print("✅ EEG dataset saved at:", DATA_PATH)


if __name__ == "__main__":
    generate_eeg_emotion_data()
