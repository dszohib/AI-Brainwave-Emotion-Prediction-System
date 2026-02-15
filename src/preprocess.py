import pandas as pd
from sklearn.preprocessing import LabelEncoder


def preprocess_data(df):
    encoder = LabelEncoder()
    df["emotion_encoded"] = encoder.fit_transform(df["emotion"])
    return df, encoder
