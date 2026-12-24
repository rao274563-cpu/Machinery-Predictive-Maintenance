# Machinery Predictive Maintenance

A machine learning-based application that predicts the probability of machinery failure within the next 24 hours using historical telemetry and operational data.

## Project Overview

Unexpected machinery failures can cause production downtime, increased maintenance costs, and operational disruptions.

This project uses machine learning to analyse machine sensor readings, maintenance history, and historical failure records to identify potential failures before they occur.

## Live Application
- App: [Click](https://machinery-predictive-maintenance-skr.streamlit.app/)

## Project Objectives

- Analyse historical machinery and sensor data.
- Perform data preprocessing and feature engineering.
- Train a machine learning model to predict failures.
- Estimate the probability of failure within the next 24 hours.
- Provide an interactive interface for exploring data and making predictions.

## Dataset

The project uses the Microsoft Predictive Maintenance dataset, which includes:

- **Telemetry:** Machine sensor readings such as voltage, rotation, pressure, and vibration.
- **Failures:** Historical machine component failures.
- **Machines:** Machine model and age information.
- **Maintenance:** Historical maintenance records.
- **Errors:** Machine error logs.

## Machine Learning Model

**Algorithm:** Random Forest Classifier

**Prediction target:** Whether a machine will experience a failure within the next 24 hours.

The model uses engineered features from historical machine data and a chronological train-test split.

### Model Evaluation

| Metric | Score |
|---|---:|
| Accuracy | 99.98% |
| Precision | 99.49% |
| Recall | 99.55% |
| F1-score | 99.52% |

*Note: Scores are rounded from the evaluation results.*

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- MLflow
- Joblib
- Streamlit

## Project Structure

```text
Machinery-Predictive-Maintenance/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_development.ipynb
│
├── src/
│   ├── dataset.py
│   ├── train.py
│   └── predict.py
│
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rao274563-cpu/Machinery-Predictive-Maintenance.git
cd Machinery-Predictive-Maintenance
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the original dataset CSV files inside `data/raw/` and run the data preprocessing notebook to generate:

```text
data/processed/predictive_maintenance_features.csv
```

### 5. Train the model

```bash
python src/train.py
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

## Application Features

- **Home:** Overview of the predictive maintenance platform.

<img width="1575" height="886" alt="Screenshot 2026-12-24 203334" src="https://github.com/user-attachments/assets/af1be21f-9e5f-447e-857c-bc1e72898abd" />



- **Data Explorer:** Explore machine information and historical telemetry.

<img width="1655" height="891" alt="Screenshot 2026-12-24 203408" src="https://github.com/user-attachments/assets/a045e2ed-c6c7-4c18-a8dd-3cd77f10056b" />



- **EDA:** Visualise sensor distributions and failure patterns.

<img width="1587" height="887" alt="image" src="https://github.com/user-attachments/assets/1cddbb4d-7153-4368-a012-55ad87639727" />



- **Predictive Model:** Select a machine and timestamp to estimate its next 24-hour failure risk.

<img width="1588" height="853" alt="Screenshot 2026-12-24 210546" src="https://github.com/user-attachments/assets/10ec1499-628d-4590-9411-f2d2573257b8" />



- **About:** Project information and author details.

<img width="1653" height="887" alt="Screenshot 2026-12-24 210632" src="https://github.com/user-attachments/assets/15fbbea2-13d2-4b1c-9fe9-ce26a176fd8a" />



## Author

**Sachin Kumar Rao**

B.Tech Computer Science Engineering

### Profiles

- LinkedIn: [Sachin Kumar Rao](https://linkedin.com/in/sachin-rao-535b0b331)
- GitHub: [rao274563-cpu](https://github.com/rao274563-cpu)

---

**Machinery Predictive Maintenance — Predict Before Failure.**
