
import os
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from preprocessing import load_data, preprocess_data
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

def train_models():
    df = load_data()

    X_train, X_test, y_train, y_test = preprocess_data(df)

    models = {
        "Logistic_Regression": LogisticRegression(
            max_iter=1000
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    results = []
    best_score = -1
    best_model = None
    best_name = None

    for name, classifier in models.items():

        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier)
        ])

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
        recall = recall_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions,
            average="macro", zero_division=0
        )

        print("\nModel:", name)
        print("Accuracy:", round(accuracy, 4))
        print("Macro Precision:", round(precision, 4))
        print("Macro Recall:", round(recall, 4))
        print("Macro F1 Score:", round(f1, 4))

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

        labels = ["good", "moderate", "poor"]

        cm = confusion_matrix(
            y_test, predictions, labels=labels
        )

        print("Confusion Matrix:")
        print(cm)

        plt.figure(figsize=(6, 4))
        sns.heatmap(
            cm, annot=True, fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels
        )
        plt.title(name)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"outputs/{name}_confusion.png")
        plt.close()

        joblib.dump(model, f"models/{name}.pkl")

        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name

    joblib.dump(best_model, "models/best_model.pkl")

    pd.DataFrame(results).to_csv(
        "outputs/model_results.csv", index=False
    )

    print("\nBest Model:", best_name)
    print("Best Macro F1 Score:", round(best_score, 4))
    print("Model Training Completed Successfully!")

if __name__ == "__main__":
    train_models()
