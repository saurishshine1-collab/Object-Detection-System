import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import pyttsx3
import threading

# ------------------ TITLE ------------------
st.title("Smart Vision AI")
st.write("Object Detection with Voice Assistance")

# ------------------ LOAD MODEL (BALANCED) ------------------
model = YOLO("yolov8s.pt")   # best balance of speed & accuracy

# ------------------ SPEAK FUNCTION ------------------
def speak(text):
    def run_speech():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    thread = threading.Thread(target=run_speech)
    thread.start()

# ------------------ SIDEBAR ------------------
option = st.sidebar.selectbox(
    "Choose Detection Mode",
    ("Image Upload Detection", "Real-Time Webcam Detection")
)

# ------------------ IMAGE DETECTION ------------------
if option == "Image Upload Detection":

    uploaded_file = st.file_uploader("Upload an Image", type=["jpg","png","jpeg"])

    if uploaded_file is not None:

        image = Image.open(uploaded_file)
        img_array = np.array(image)

        # Resize for consistency
        img_array = cv2.resize(img_array, (640, 640))

        st.image(image, caption="Uploaded Image", use_column_width=True)

        # Detection
        results = model(img_array, conf=0.6)

        result_image = results[0].plot()
        st.image(result_image, caption="Detected Objects", use_column_width=True)

        # Extract detected objects
        boxes = results[0].boxes
        names = model.names

        detected = []
        for box in boxes:
            cls = int(box.cls)
            detected.append(names[cls])

        detected_objects = list(set(detected))

        st.write("Detected Objects:", detected_objects)

        if st.button("Speak Detected Objects"):
            if detected_objects:
                speak("Detected objects are " + ", ".join(detected_objects))

# ------------------ WEBCAM DETECTION (OPTIMIZED) ------------------
if option == "Real-Time Webcam Detection":

    st.write("Click Start Camera")

    run = st.checkbox("Start Webcam")

    FRAME_WINDOW = st.image([])

    camera = cv2.VideoCapture(0)

    detected_objects_prev = []
    frame_count = 0

    while run:
        ret, frame = camera.read()

        if not ret:
            st.error("Camera not working")
            break

        frame_count += 1

        # SKIP FRAMES FOR SPEED
        if frame_count % 3 != 0:
            continue

        # Resize smaller for faster processing
        frame = cv2.resize(frame, (416, 416))

        # Detection
        results = model(frame, conf=0.6)

        result_frame = results[0].plot()
        FRAME_WINDOW.image(result_frame, channels="BGR")

        # Extract detected objects
        boxes = results[0].boxes
        names = model.names

        detected = []
        for box in boxes:
            cls = int(box.cls)
            detected.append(names[cls])

        detected_objects = list(set(detected))

        # Speak only when objects change
        if detected_objects != detected_objects_prev and len(detected_objects) > 0:
            speak("Detected " + ", ".join(detected_objects))
            detected_objects_prev = detected_objects

    camera.release()