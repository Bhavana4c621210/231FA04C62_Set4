
import mlflow
import mlflow.sklearn
import pandas as pd
import joblib

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Air_Quality_Classification")

results = pd.read_csv("outputs/model_results.csv")

for _, row in results.iterrows():

    name = row["Model"]
    model = joblib.load(f"models/{name}.pkl")

    with mlflow.start_run(run_name=name):

        classifier = model.named_steps["classifier"]

        # Log model parameters
        mlflow.log_params(classifier.get_params())

        # Log evaluation metrics
        mlflow.log_metric("accuracy", row["Accuracy"])
        mlflow.log_metric("macro_precision", row["Precision"])
        mlflow.log_metric("macro_recall", row["Recall"])
        mlflow.log_metric("macro_f1", row["F1"])

        # Log trained model
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )

        # Log confusion matrix
        mlflow.log_artifact(
            f"outputs/{name}_confusion.png"
        )

        # Log model file
        mlflow.log_artifact(f"models/{name}.pkl")

        print(name, "Logged Successfully!")

# Select best model
best = results.loc[results["F1"].idxmax()]

print("\nBest Model:", best["Model"])
print("Best Macro F1 Score:", best["F1"])

print("\nMLflow Tracking Completed Successfully!")
