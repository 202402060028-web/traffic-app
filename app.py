import streamlit as st
import joblib
import numpy as np

# ---- HEADER ----
st.markdown(
    """
    <h1 style='display:flex; align-items:center; gap:12px;'>
        <span style="font-size:40px;">🚦</span>
        Traffic Congestion Prediction App
    </h1>
    <p style='font-size:18px; color:gray; margin-top:-10px;'>
        Prediction of traffic situation based on vehicle counts.
    </p>
    """,
    unsafe_allow_html=True
)

# ------------------------------
# Load model and encoders
# ------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    encoders = joblib.load("encoders.pkl")
    return model, encoders

model, encoders = load_artifacts()

# ------------------------------
# Labels (same as training)
# ------------------------------
time_labels = encoders['Time'].classes_
day_labels  = encoders['Day of the week'].classes_

target_encoder = encoders['Traffic Situation']

# ------------------------------
# Inputs
# ------------------------------
time = st.selectbox("Select Time", list(time_labels))
date = st.number_input("Date (1–31)", 1, 31, 10)
day = st.selectbox("Day of the Week", list(day_labels))
car = st.number_input("Car Count", 0, 500, 50)
bike = st.number_input("Bike Count", 0, 500, 20)
bus = st.number_input("Bus Count", 0, 200, 10)
truck = st.number_input("Truck Count", 0, 200, 5)

# Auto calculate
total = car + bike + bus + truck
st.info(f"🧮 Total Vehicles (auto-calculated): {total}")

# ------------------------------
# Predict
# ------------------------------
if st.button("Predict Traffic Situation"):

    # encode using same encoders (very important)
    time_encoded = encoders['Time'].transform([time])[0]
    day_encoded  = encoders['Day of the week'].transform([day])[0]

    features = np.array([[time_encoded, date, day_encoded, car, bike, bus, truck, total]])

    pred = model.predict(features)[0]

    # convert back to original label
    pred_label = target_encoder.inverse_transform([pred])[0]

    st.success(f"🚦 Predicted Traffic Situation: **{pred_label.upper()}**")

st.markdown("---")
st.caption("Developed using Streamlit + ML")
