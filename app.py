# ======================================================
# ADVANCED UI - PRODUCTION TIME PREDICTION SYSTEM
# Light Theme Multi-Section Version
# ======================================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Smart Manufacturing AI", layout="wide")

# ======================================================
# LIGHT THEME CSS
# ======================================================

st.markdown("""
<style>

/* Font */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;500;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Poppins', sans-serif;
    color: #2c3e50;
}

/* Main Background */
.stApp {
    background-color: #f4f7fb;
}

/* Header Section */
.section-header {
    background: #e3f2fd;
    padding: 25px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.08);
}

/* Input Section */
.section-input {
    background: #ffffff;
    padding: 25px;
    border-radius: 15px;
    margin-bottom: 25px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.06);
}

/* Result Section */
.section-result {
    background: #f1f8e9;
    padding: 25px;
    border-radius: 15px;
    margin-top: 20px;
    margin-bottom: 25px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.08);
}

/* Analytics Section */
.section-analytics {
    background: #fff3e0;
    padding: 25px;
    border-radius: 15px;
    margin-top: 20px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.08);
}

/* Button */
.stButton>button {
    background: #1976d2;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 17px;
    border: none;
    transition: 0.3s ease;
}

.stButton>button:hover {
    background: #0d47a1;
    transform: scale(1.03);
}

/* Fade animation */
.block-container {
    animation: fadeIn 0.8s ease-in;
}

@keyframes fadeIn {
    from {opacity:0; transform:translateY(10px);}
    to {opacity:1; transform:translateY(0);}
}

h1, h2, h3 {
    color: #1a237e;
}

</style>
""", unsafe_allow_html=True)

# ======================================================
# SYNTHETIC MODEL TRAINING
# ======================================================

np.random.seed(42)
n = 2000

data = pd.DataFrame({
    "machine_speed": np.random.uniform(500, 2000, n),
    "temperature": np.random.uniform(20, 100, n),
    "workers": np.random.randint(2, 15, n),
    "machine_age": np.random.uniform(1, 15, n),
    "defect_rate": np.random.uniform(0, 5, n),
    "workload": np.random.randint(50, 500, n)
})

data["production_time"] = (
    5000/data["machine_speed"] +
    0.5*data["temperature"] +
    10*data["defect_rate"] +
    2*data["machine_age"] -
    3*data["workers"] +
    0.05*data["workload"] +
    np.random.normal(0, 5, n)
)

X = data.drop("production_time", axis=1)
y = data["production_time"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestRegressor()
model.fit(X_scaled, y)

# ======================================================
# HEADER
# ======================================================

st.markdown('<div class="section-header">', unsafe_allow_html=True)
st.title("🏭 Smart Manufacturing Production Time Predictor")
st.markdown("### AI-Powered Production Analytics Dashboard")
st.markdown('</div>', unsafe_allow_html=True)

# ======================================================
# INPUT SECTION
# ======================================================

st.markdown('<div class="section-input">', unsafe_allow_html=True)
st.markdown("## 🔧 Machine Configuration")

col1, col2, col3 = st.columns(3)

with col1:
    machine_speed = st.slider("Machine Speed (RPM)", 500, 2000, 1200)
    temperature = st.slider("Temperature (°C)", 20, 100, 50)

with col2:
    workers = st.slider("Workers", 2, 15, 6)
    machine_age = st.slider("Machine Age (Years)", 1, 15, 5)

with col3:
    defect_rate = st.slider("Defect Rate (%)", 0.0, 5.0, 1.0)
    workload = st.slider("Workload (Units)", 50, 500, 200)

predict_btn = st.button("🚀 Predict Production Time")
st.markdown('</div>', unsafe_allow_html=True)

# ======================================================
# PREDICTION SECTION
# ======================================================

if predict_btn:

    input_data = np.array([[machine_speed, temperature, workers,
                            machine_age, defect_rate, workload]])

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    st.markdown('<div class="section-result">', unsafe_allow_html=True)
    st.markdown("## 📊 Prediction Result")

    colA, colB, colC = st.columns(3)

    with colA:
        st.metric("Estimated Time (mins)", f"{prediction:.2f}")

    with colB:
        efficiency = max(0, 100 - prediction)
        st.metric("Efficiency Score", f"{efficiency:.1f}%")

    with colC:
        status = "Optimal" if prediction < 60 else "Delay Risk"
        st.metric("Status", status)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prediction,
        title={'text': "Production Time"},
        gauge={'axis': {'range': [0, 120]}}
    ))

    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ======================================================
# ANALYTICS SECTION
# ======================================================

st.markdown('<div class="section-analytics">', unsafe_allow_html=True)
st.markdown("## 📈 Historical Analytics")

fig3 = px.scatter(
    data,
    x="machine_speed",
    y="production_time",
    color="temperature",
    color_continuous_scale="Turbo"
)

st.plotly_chart(fig3, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)