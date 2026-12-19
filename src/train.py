import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

import os
from dataset import load_dataset, prepare_data

import mlflow
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def train_model(x_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(x_train, y_train)

    return model


def evaluate_model(model, x_test, y_test):
    predictions = model.predict(x_test)

    print("Classification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return predictions


def save_model(model, feature_columns, output_path):
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns
        },
        output_path
    )

    print(f"Model saved to: {output_path}")
    
    
if __name__ == "__main__":

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Machinery Predictive Maintenance")

    with mlflow.start_run():

        # Load dataset
        df = load_dataset(
            "data/processed/predictive_maintenance_features.csv"
        )

        # Prepare data
        x_train, x_test, y_train, y_test = prepare_data(df)

        # Train model
        model = train_model(x_train, y_train)

        # Evaluate model
        predictions = evaluate_model(model, x_test, y_test)

        # Log model parameters
        mlflow.log_params({
            "n_estimators": 100,
            "max_depth": 15,
            "class_weight": "balanced",
            "random_state": 42
        })

        # Log evaluation metrics
        mlflow.log_metrics({
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions),
            "recall": recall_score(y_test, predictions),
            "f1_score": f1_score(y_test, predictions)
        })

        # Save and log model
        os.makedirs("models", exist_ok=True)

        save_model(
            model,
            x_train.columns.tolist(),
            "models/random_forest_model.joblib"
        )

        mlflow.log_artifact("models/random_forest_model.joblib")

        print("Training pipeline with MLflow completed!")