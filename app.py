
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


import sys

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from dataset import load_dataset, prepare_data
from predict import load_model, predict_failure_risk


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Machinery Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# 2. CUSTOM STYLING
# =====================================================

st.markdown("""
<style>
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #888888;
        font-size: 16px;
        margin-bottom: 25px;
    }

    .hero {
        padding: 25px 30px;
        border-radius: 18px;
        background: linear-gradient(120deg, #172554, #312e81);
        color: white;
        text-align: center;
        margin-top: 20px;
        margin-bottom: 30px;
    }

    .hero h1 {
        font-size: 38px;
        color: white;
    }

    .hero p {
        font-size: 17px;
        color: #dbeafe;
    }

    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        padding: 18px;
        border-radius: 12px;
    }

    div.stButton > button {
        border-radius: 9px;
        font-weight: 600;
    }

    h2, h3 {
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. PROJECT HEADER
# =====================================================

st.markdown(
    '<div class="main-title">'
    '⚙️ Machinery Predictive Maintenance'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Failure Prediction Platform'
    '</div>',
    unsafe_allow_html=True
)

# =====================================================
# 4. HORIZONTAL NAVIGATION
# =====================================================

pages = [
    "🏠 Home",
    "📚 Data Explorer",
    "📊 EDA",
    "✨ Predictive Model",
    "ℹ️ About"
]

left, center, right = st.columns([2, 5, 1])

with center:
    selected_page = st.radio(
        "Main Navigation",
        pages,
        horizontal=True,
        label_visibility="collapsed"
    )

st.divider()


# =====================================================
# HOME PAGE
# =====================================================

if selected_page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>Predict Before Failure.</h1>
        <p>
        Monitor machinery conditions, analyse operational data,
        and predict potential machine failures within the next 24 hours.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Platform Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Machines", "100")

    with col2:
        st.metric("Telemetry Records", "876,100")

    with col3:
        st.metric("Prediction Window", "24 Hours")

    st.divider()

    st.subheader("Explore the Platform")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📚 Data Explorer")
        st.write(
            "Explore machine information, sensor readings, "
            "maintenance records and historical failures."
        )

        st.markdown("### 📊 Exploratory Data Analysis")
        st.write(
            "Understand sensor behaviour, failure patterns "
            "and machine operating conditions."
        )

    with col2:
        st.markdown("### ✨ Predictive Model")
        st.write(
            "Use the trained Random Forest model to estimate "
            "the probability of a machine failure within 24 hours."
        )

        st.markdown("### ⚙️ Machine Learning")
        st.write(
            "Powered by machine learning, feature engineering "
            "and MLflow experiment tracking."
        )


# =====================================================
# DATA EXPLORER
# =====================================================

elif selected_page == "📚 Data Explorer":

    st.title("📚 Machine Data Explorer")

    st.write(
        "Explore machine information and historical sensor readings."
    )

    BASE_DIR = Path(__file__).resolve().parent

    telemetry_path = BASE_DIR / "data" / "raw" / "PdM_telemetry.csv"
    machines_path = BASE_DIR / "data" / "raw" / "PdM_machines.csv"

    @st.cache_data
    def load_telemetry():
        return pd.read_csv(telemetry_path, parse_dates=["datetime"])

    @st.cache_data
    def load_machines():
        return pd.read_csv(machines_path)

    telemetry = load_telemetry()
    machines = load_machines()

    selected_machine = st.selectbox(
        "Select Machine",
        sorted(telemetry["machineID"].unique())
    )

    machine_data = telemetry[
        telemetry["machineID"] == selected_machine
    ].copy()

    machine_info = machines[
        machines["machineID"] == selected_machine
    ]

    st.subheader(f"Machine {selected_machine} Overview")

    if not machine_info.empty:
        col1, col2 = st.columns(2)

        with col1:
            st.metric("Machine Model", machine_info.iloc[0]["model"])

        with col2:
            st.metric("Machine Age", f'{machine_info.iloc[0]["age"]} years')

    st.divider()

    st.subheader("Sensor Readings")

    col1, col2, col3, col4 = st.columns(4)

    for column, sensor in zip(
        [col1, col2, col3, col4],
        ["volt", "rotate", "pressure", "vibration"]
    ):
        with column:
            st.metric(
                sensor.capitalize(),
                f'{machine_data[sensor].iloc[-1]:.2f}'
            )

    st.subheader("Historical Telemetry")

    st.dataframe(
        machine_data.sort_values("datetime", ascending=False),
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# EXPLORATORY DATA ANALYSIS
# =====================================================

elif selected_page == "📊 EDA":

    st.title("📊 Exploratory Data Analysis")

    st.write(
        "Analyse machine sensor behaviour, operational patterns "
        "and historical failure events."
    )

    BASE_DIR = Path(__file__).resolve().parent

    telemetry_path = BASE_DIR / "data" / "raw" / "PdM_telemetry.csv"
    failures_path = BASE_DIR / "data" / "raw" / "PdM_failures.csv"
    machines_path = BASE_DIR / "data" / "raw" / "PdM_machines.csv"

    @st.cache_data
    def load_eda_data():
        telemetry = pd.read_csv(telemetry_path)
        failures = pd.read_csv(failures_path)
        machines = pd.read_csv(machines_path)
        return telemetry, failures, machines

    telemetry, failures, machines = load_eda_data()

    # Overview metrics
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Machines", machines["machineID"].nunique())

    with col2:
        st.metric("Telemetry Records", f"{len(telemetry):,}")

    with col3:
        st.metric("Recorded Failure Events", len(failures))

    st.divider()

    # Sensor distributions
    st.subheader("1. Sensor Distribution")

    sensor = st.selectbox(
        "Select Sensor",
        ["volt", "rotate", "pressure", "vibration"]
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        telemetry[sensor].dropna(),
        bins=40,
        edgecolor="black"
    )

    ax.set_xlabel(sensor.capitalize())
    ax.set_ylabel("Frequency")
    ax.set_title(f"{sensor.capitalize()} Distribution")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Failure analysis
    st.subheader("2. Failure Events by Component")

    failure_counts = failures["failure"].value_counts()

    st.bar_chart(failure_counts)

    st.divider()

    # Machine model distribution
    st.subheader("3. Machine Model Distribution")

    model_counts = machines["model"].value_counts()

    st.bar_chart(model_counts)

    st.divider()

    # Failure timeline
    st.subheader("4. Historical Failure Timeline")

    failures["datetime"] = pd.to_datetime(failures["datetime"])

    monthly_failures = (
        failures.set_index("datetime")
        .resample("ME")
        .size()
    )

    st.line_chart(monthly_failures)


# =====================================================
# PREDICTIVE MODEL
# =====================================================

elif selected_page == "✨ Predictive Model":

    st.title("✨ Machine Failure Prediction")

    st.write(
        "Select a machine and a telemetry timestamp "
        "to predict its failure risk within the next 24 hours."
    )

    BASE_DIR = Path(__file__).resolve().parent

    DATA_PATH = (
        BASE_DIR / "data" / "processed" /
        "predictive_maintenance_features.csv"
    )

    MODEL_PATH = BASE_DIR / "models" / "random_forest_model.joblib"

    @st.cache_data
    def load_prediction_data():
        data = load_dataset(str(DATA_PATH))
        _, x_test, _, _ = prepare_data(data)
        return data, x_test

    @st.cache_resource
    def load_trained_model():
        return load_model(str(MODEL_PATH))

    df, x_test = load_prediction_data()
    model, feature_columns = load_trained_model()

    # Available test records
    records = df.loc[
        x_test.index, ["datetime", "machineID"]
    ]

    st.subheader("Select Machine")

    machine_id = st.selectbox(
        "Machine ID",
        sorted(records["machineID"].unique())
    )

    machine_records = records[
        records["machineID"] == machine_id
    ]

    selected_index = st.selectbox(
        "Select Telemetry Date and Time",
        machine_records.index.tolist(),
        format_func=lambda idx: machine_records.loc[
            idx, "datetime"
        ].strftime("%Y-%m-%d %H:%M")
    )

    if st.button(
        "✨ Predict Failure Risk",
        type="primary",
        use_container_width=True
    ):

        input_data = x_test.loc[[selected_index]]

        result = predict_failure_risk(
            model,
            input_data,
            feature_columns
        )

        probability = result["failure_probability"].iloc[0]
        prediction = result["prediction_failures"].iloc[0]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Failure Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            if prediction == 1:
                st.error("Potential Failure Predicted")
            else:
                st.success("No Failure Predicted")

        st.progress(float(probability))

        st.caption(
            "Prediction window: Next 24 hours"
        )

elif selected_page == "ℹ️ About":

    st.title("ℹ️ About This Project")

    st.write("""
    Machinery Predictive Maintenance is a machine learning project
    designed to predict potential machine failures within the next
    24 hours using historical sensor and operational data.
    """)

    st.divider()

    st.subheader("🎯 Project Objective")

    st.write("""
    The objective is to identify machines at risk of failure before
    breakdowns occur, helping reduce unexpected downtime and
    improve maintenance planning.
    """)

    st.subheader("⚙️ How It Works")

    st.write("""
    1. Collect historical machine telemetry and maintenance data.
    2. Process sensor readings and engineer relevant features.
    3. Train a Random Forest classification model.
    4. Estimate the probability of failure within the next 24 hours.
    """)

    st.subheader("🤖 Machine Learning Model")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Algorithm", "Random Forest")

    with col2:
        st.metric("Prediction Window", "24 Hours")

    st.subheader("🛠️ Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - MLflow
    - Streamlit
    - Matplotlib
    """)
    
    

    st.subheader("📊 Dataset")

    st.write("""
    The project uses the Microsoft Predictive Maintenance dataset,
    containing machine telemetry, failure records, maintenance
    history, error logs and machine information.
    """)
    
    st.subheader("👨‍💻 Author")

    st.markdown("""
    **Sachin Kumar Rao**

    B.Tech Computer Science Engineering

    ### Profiles

    - LinkedIn: [Sachin K Rao](https://linkedin.com/in/sachin-rao-535b0b331)
    - GitHub: [rao274563-cpu](https://github.com/rao274563-cpu)
    """)

st.divider()

st.markdown(
    "<div style='text-align:center; color:gray;'>"
    "⚙️ Machinery Predictive Maintenance | "
    "Machine Learning Based Failure Prediction"
    "</div>",
    unsafe_allow_html=True
)
