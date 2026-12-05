from preprocessing import load_data, preprocess_data
from train import train_models

def pipeline():
    print("Step 1: Loading Data")
    df = load_data()

    print("Step 2: Preprocessing Data")
    preprocess_data(df)

    print("Step 3: Training and Evaluation")
    train_models()

    print("Pipeline Executed Successfully!")

if __name__ == "__main__":
    pipeline()