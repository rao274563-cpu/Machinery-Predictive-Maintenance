import joblib
import pandas as pd

def load_model(model_path):
    saved_data = joblib.load(model_path)
    
    return saved_data['model'], saved_data['feature_columns']

def predict_failure_risk(model, input_data, feature_columns):
    input_data = input_data[feature_columns]
    
    probabilities = model.predict_proba(input_data)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    
    results = pd.DataFrame({
        "failure_probability": probabilities,
        "prediction_failures": predictions
    })
    
    return results


if __name__ == "__main__":

    from dataset import load_dataset, prepare_data

    # Load and prepare data
    df = load_dataset(
        "data/processed/predictive_maintenance_features.csv"
    )

    _, x_test, _, _ = prepare_data(df)

    # Load saved model
    model, feature_columns = load_model(
        "models/random_forest_model.joblib"
    )

    # Predict on five test records
    results = predict_failure_risk(
        model,
        x_test.iloc[:5],
        feature_columns
    )

    print("Prediction Results:")
    print(results)