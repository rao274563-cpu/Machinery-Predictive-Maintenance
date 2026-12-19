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