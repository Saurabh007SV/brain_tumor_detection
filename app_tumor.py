import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model once
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("tumor_model.h5")
    return model

model = load_model()

st.title("🧠 Brain Tumor Detection")
st.write("Upload an MRI image, and the model will predict whether it has a tumor or not.")

uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI", use_container_width=True)

    # Resize (⚠️ change to match your model input size, e.g., 224 if needed)
    img_resized = image.resize((225, 225))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    st.write("✅ Image preprocessed. Shape:", img_array.shape)

    # Prediction
    prediction = model.predict(img_array)
    st.write("✅ Raw prediction:", prediction)

    # Handle binary vs softmax
    if prediction.shape[-1] == 1:
        result = "Tumor" if prediction[0][0] > 0.5 else "No Tumor"
        confidence = prediction[0][0] if result == "Tumor" else 1 - prediction[0][0]
    else:
        classes = ["No Tumor", "Tumor"]
        result = classes[np.argmax(prediction)]
        confidence = np.max(prediction)

    st.subheader(f"Prediction: **{result}**")
    st.write(f"Confidence: {confidence:.2f}")
