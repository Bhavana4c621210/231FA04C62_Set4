
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data():
    return pd.read_csv("set4_air_quality.csv")

def preprocess_data(df):
    df = df.drop_duplicates()
    df = df.dropna(subset=["air_quality"])

    X = df.drop(columns=["air_quality"])
    y = df["air_quality"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
