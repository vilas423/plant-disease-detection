from pathlib import Path
import streamlit as st
from PIL import Image
from src.predict import load_model, predict_image

st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿", layout="centered")
st.title("🌿 Plant Disease Detection")
st.write("Upload a clear plant-leaf image to get an AI model prediction.")
st.warning("Educational prototype only. Do not use this prediction alone to make pesticide or treatment decisions.")

checkpoint_path = Path("models/best_model.pth")
if not checkpoint_path.exists():
    st.error("Trained model not found. Follow the README to prepare data and train the model first.")
    st.stop()

@st.cache_resource
def get_predictor(path):
    return load_model(path)

model, classes, transform, device = get_predictor(str(checkpoint_path))
threshold = st.slider("Minimum confidence to show a class", 0.0, 1.0, 0.65, 0.05)
uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)
    if st.button("Detect disease", type="primary"):
        result = predict_image(image, model, classes, transform, device, threshold)
        if result["label"].startswith("Uncertain"):
            st.warning(result["label"])
        else:
            st.success(f"Predicted class: {result['label']}")
        st.metric("Model confidence", f"{result['confidence']:.1%}")
        st.caption("Confidence is not a calibrated probability of correctness.")
