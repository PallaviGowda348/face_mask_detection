import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

# Load trained model
model = load_model(r"C:\Users\USER\Desktop\Face_Mask_Detection\mask_detector_model.h5")

# Load face detector
face_cascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

st.set_page_config(page_title="Face Mask Detection", layout="centered")

st.title("😷 Face Mask Detection App")
st.write("Upload an image to detect whether a person is wearing a mask.")

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img = np.array(image)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:
        face = img[y:y+h, x:x+w]

        face_resized = cv2.resize(face, (128, 128))
        face_resized = face_resized / 255.0
        face_resized = np.expand_dims(face_resized, axis=0)

        pred = model.predict(face_resized)[0][0]

        if pred > 0.5:
            label = "No Mask"
            color = (255, 0, 0)
        else:
            label = "Mask"
            color = (0, 255, 0)

        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(
            img,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    st.image(img, caption="Prediction Result", use_column_width=True)