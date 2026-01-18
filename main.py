import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw
import cv2
from pathlib import Path

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent
HOME_IMG_PATH = BASE_DIR / "home_page.jpeg"
MODEL_PATH = BASE_DIR / "trained_plant_disease_model.keras"

# -------------------------------
# Load model only once (FAST)
# -------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(str(MODEL_PATH))

# -------------------------------
# Leaf Detection Function
# -------------------------------
def is_leaf_image(image: Image.Image):
    """Detect if the uploaded image likely contains a leaf."""
    hsv_image = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2HSV)
    green_mask = cv2.inRange(hsv_image, (25, 40, 40), (90, 255, 255))
    green_percentage = np.sum(green_mask > 0) / (green_mask.shape[0] * green_mask.shape[1])
    return green_percentage > 0.1

# -------------------------------
# Tensorflow Model Prediction
# -------------------------------
def model_prediction(uploaded_file, threshold=0.75):
    model = load_model()

    # Convert uploaded file -> PIL Image
    original_image = Image.open(uploaded_file).convert("RGB")

    # Pre-check: must be leaf
    if not is_leaf_image(original_image):
        return -2

    # Preprocess image
    resized = original_image.resize((128, 128))
    input_arr = np.array(resized, dtype=np.float32)
    input_arr = np.expand_dims(input_arr, axis=0)  # (1, 128, 128, 3)

    # Prediction
    predictions = model.predict(input_arr, verbose=0)
    confidence = float(np.max(predictions))

    if confidence < threshold:
        return -1
    return int(np.argmax(predictions))

# -------------------------------
# Disease Segmentation (Highlight)
# -------------------------------
def segment_leaf_disease_accurately(image: Image.Image):
    cv_image = np.array(image.convert("RGB"))

    hsv_image = cv2.cvtColor(cv_image, cv2.COLOR_RGB2HSV)
    saturation_channel = hsv_image[:, :, 1]

    _, binary = cv2.threshold(
        saturation_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mask = np.zeros_like(binary)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    gray = cv2.cvtColor(cv_image, cv2.COLOR_RGB2GRAY)
    diseased_mask = cv2.inRange(gray, 120, 180)
    diseased_mask = cv2.bitwise_and(diseased_mask, diseased_mask, mask=mask)

    diseased_contours, _ = cv2.findContours(
        diseased_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    output_image = image.copy()
    draw = ImageDraw.Draw(output_image)

    for contour in diseased_contours:
        x, y, w, h = cv2.boundingRect(contour)
        cx, cy = x + w // 2, y + h // 2
        radius = max(w, h) // 2
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     outline="red", width=3)

    return output_image

# -------------------------------
# UI
# -------------------------------
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page", ["Home", "About", "Disease Recognition"])

if app_mode == "Home":
    st.header("PLANT DISEASE RECOGNITION SYSTEM")

    # Safe image loading
    if HOME_IMG_PATH.exists():
        st.image(str(HOME_IMG_PATH))
    else:
        st.warning("home_page.jpeg not found in project folder.")

    st.markdown("""
    Welcome to the Plant Disease Recognition System! 🌿🔍  
    Upload an image of a plant leaf, and our system will analyze it to detect disease.
    """)

elif app_mode == "About":
    st.header("About")
    st.markdown("""
    #### About Dataset
    The dataset consists of images of healthy and diseased crop leaves,
    categorized into 38 different classes.
    """)

elif app_mode == "Disease Recognition":
    st.header("Disease Recognition")

    test_image = st.file_uploader("Choose an Image:", type=["jpg", "jpeg", "png"])

    if test_image is not None:
        image = Image.open(test_image).convert("RGB")
        st.image(image, caption="Uploaded Image")

        class_name = [
            "Apple_Apple_scab", "Apple_Black_rot", "Apple_Cedar_apple_rust", "Apple_healthy",
            "Blueberry__healthy", "Cherry(including_sour)_Powdery_mildew",
            "Cherry_(including_sour)healthy", "Corn(maize)_Cercospora_leaf_spot Gray_leaf_spot",
            "Corn_(maize)Common_rust", "Corn_(maize)Northern_Leaf_Blight", "Corn(maize)_healthy",
            "Grape_Black_rot", "Grape_Esca(Black_Measles)", "Grape_Leaf_blight(Isariopsis_Leaf_Spot)",
            "Grape_healthy", "Orange_Haunglongbing(Citrus_greening)", "Peach__Bacterial_spot",
            "Peach_healthy", "Pepper,_bell_Bacterial_spot", "Pepper,_bell_healthy",
            "Potato_Early_blight", "Potato_Late_blight", "Potato_healthy",
            "Raspberry_healthy", "Soybean_healthy", "Squash_Powdery_mildew",
            "Strawberry_Leaf_scorch", "Strawberry_healthy", "Tomato_Bacterial_spot",
            "Tomato_Early_blight", "Tomato_Late_blight", "Tomato_Leaf_Mold",
            "Tomato_Septoria_leaf_spot", "Tomato_Spider_mites Two-spotted_spider_mite",
            "Tomato_Target_Spot", "Tomato_Tomato_Yellow_Leaf_Curl_Virus", "Tomato_Tomato_mosaic_virus",
            "Tomato___healthy"
        ]

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Predict Disease"):
                # Important: reset pointer to beginning
                test_image.seek(0)
                result_index = model_prediction(test_image)

                if result_index == -2:
                    st.error("Uploaded image does not appear to be a leaf. Upload a valid plant leaf image.")
                elif result_index == -1:
                    st.error("Leaf image not recognized (low confidence). Try another image.")
                else:
                    st.success(f"Prediction: {class_name[result_index]}")

        with col2:
            if st.button("Highlight Diseased Areas"):
                diseased_image = segment_leaf_disease_accurately(image.copy())
                st.image(diseased_image, caption="Diseased Areas Highlighted")
