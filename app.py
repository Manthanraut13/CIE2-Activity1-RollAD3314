
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Page configuration
st.set_page_config(
    page_title="Auto MPG Predictor",
    page_icon="🚗",
    layout="centered"
)

# Load and train model
@st.cache_resource
def train_model():
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
    df = pd.read_csv(url)

    df = df.dropna(subset=[
        "mpg", "displacement", "horsepower",
        "weight", "acceleration", "model_year"
    ])

    features = [
        "displacement",
        "horsepower",
        "weight",
        "acceleration",
        "model_year"
    ]

    X = df[features]
    y = df["mpg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return model, rmse, r2

# Train model
try:
    model, rmse, r2 = train_model()
except Exception as e:
    st.error(f"Unable to load or train the model: {e}")
    st.stop()

# Application UI
st.title("🚗 Auto MPG Predictor")
st.write(
    "Predict the fuel efficiency of a car using "
    "Multiple Linear Regression."
)

st.info(
    "This model uses historical Auto MPG data "
    "covering cars from model years 1970–1982."
)

st.subheader("Enter Car Specifications")

col1, col2 = st.columns(2)

with col1:
    displacement = st.slider(
        "Displacement (cu. in.)",
        68, 455, 150
    )

    horsepower = st.slider(
        "Horsepower (hp)",
        46, 230, 100
    )

    weight = st.slider(
        "Weight (lbs)",
        1613, 5140, 2800
    )

with col2:
    acceleration = st.slider(
        "Acceleration (seconds)",
        8.0, 24.8, 15.0, step=0.1
    )

    model_year = st.slider(
        "Model Year",
        70, 82, 78,
        format="%d"
    )

if st.button("Predict MPG", type="primary", use_container_width=True):

    input_data = pd.DataFrame([{
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": model_year
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed!")

    st.metric(
        label="Predicted Fuel Efficiency",
        value=f"{prediction:.2f} MPG"
    )

    st.caption(
        "This is an estimate based on historical vehicle data, "
        "not a guaranteed real-world mileage."
    )

    if prediction < 15:
        st.warning("Low fuel efficiency")
    elif prediction < 25:
        st.info("Moderate fuel efficiency")
    else:
        st.success("Relatively high fuel efficiency")

st.divider()

# Model performance
st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("Test RMSE", f"{rmse:.2f} MPG")
col2.metric("Test R²", f"{r2:.3f}")

st.caption(
    "Model: Multiple Linear Regression | "
    "Train-test split: 80:20 | Random state: 42"
)

st.divider()
st.caption("CIE 2 – Activity 1 | Regression and Classification Algorithms")
st.caption("Developed by Manthan Raut | Roll No. AD3314")
