import streamlit as st
from src.predictor import Predictor

st.title("AI vs Real Image Detector")

@st.cache_resource
def load_model():
    return Predictor("model.pth")

predictor = load_model()

file = st.file_uploader("Upload image", type=["jpg","png","jpeg"])

if file:
    st.image(file)

    if st.button("Analyze"):
        label, conf = predictor.predict(file)
        st.write(f"Prediction: {label} ({conf:.2%})")