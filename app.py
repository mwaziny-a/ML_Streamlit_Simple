from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"

st.set_page_config(page_title="Breast Cancer Prediction App", page_icon="🩺")

@st.cache_resource

def load_artifact():
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
model = artifact["model"]
features = artifact["features"]
accuracy = artifact["accuracy"]
target_names = artifact["target_names"]

st.title("🩺 Breast Cancer Prediction App")
st.write(
    "A simple machine learning app that predicts whether a tumor is more likely to be "
    "**malignant** or **benign** based on medical measurements."
)

st.subheader("Enter feature values")

# Sensible defaults within typical ranges
user_input = {
    "mean radius": st.slider("Mean Radius", min_value=5.0, max_value=30.0, value=14.0, step=0.1),
    "mean texture": st.slider("Mean Texture", min_value=5.0, max_value=40.0, value=19.0, step=0.1),
    "mean perimeter": st.slider("Mean Perimeter", min_value=40.0, max_value=200.0, value=90.0, step=0.1),
    "mean area": st.slider("Mean Area", min_value=100.0, max_value=2600.0, value=650.0, step=1.0),
    "mean smoothness": st.slider("Mean Smoothness", min_value=0.05, max_value=0.2, value=0.1, step=0.001),
}

input_df = pd.DataFrame([user_input])[features]

col1, col2 = st.columns(2)

with col1:
    if st.button("Predict"):
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        predicted_label = target_names[prediction].capitalize()
        st.success(f"Prediction: {predicted_label}")
        st.write(f"Probability of Malignant: **{probabilities[0]:.2%}**")
        st.write(f"Probability of Benign: **{probabilities[1]:.2%}**")

with col2:
    if st.button("Reset inputs"):
        st.rerun()

st.subheader("Model performance")
st.write(f"Test Accuracy: **{accuracy:.2%}**")

st.subheader("Input preview")
st.dataframe(input_df, use_container_width=True)
