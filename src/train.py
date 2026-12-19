import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix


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