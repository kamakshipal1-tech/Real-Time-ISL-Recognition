import os
import time
import pickle
import tempfile
import urllib.request
from collections import deque, Counter
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

st.set_page_config(page_title="Real-Time ISL Recognition", layout="wide")
st.title("Real-Time Indian Sign Language (ISL) Recognition")

if not os.path.exists("isl_bilstm_model.keras") or not os.path.exists("label_encoder.pkl"):
    st.error("Missing 'isl_bilstm_model.keras' or 'label_encoder.pkl' in the current folder!")
    st.stop()

POSE_MODEL = "pose_landmarker_lite.task"
HAND_MODEL = "hand_landmarker.task"

BASE = "https://" + "storage." + "googleapis.com" + "/mediapipe-models/"
POSE_URL = BASE + "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
HAND_URL = BASE + "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


if not os.path.exists(POSE_MODEL):
    with st.spinner("Downloading MediaPipe Pose Landmarker..."):
        urllib.request.urlretrieve(POSE_URL, POSE_MODEL)

if not os.path.exists(HAND_MODEL):
    with st.spinner("Downloading MediaPipe Hand Landmarker..."):
        urllib.request.urlretrieve(HAND_URL, HAND_MODEL)

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("isl_bilstm_model.keras")
    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=vision.RunningMode.IMAGE,
    )
    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    pose_detector = vision.PoseLandmarker.create_from_options(pose_opts)
    hand_detector = vision.HandLandmarker.create_from_options(hand_opts)
    return model, le, pose_detector, hand_detector

with st.spinner("Loading ISL model and MediaPipe detectors..."):
    model, le, pose_detector, hand_detector = load_artifacts()

def extract_and_normalize(rgb_frame):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    pose_res = pose_detector.detect(mp_image)
    hand_res = hand_detector.detect(mp_image)

    seq = np.zeros((75, 3), dtype=np.float32)

    if pose_res.pose_landmarks:
        for i, lm in enumerate(pose_res.pose_landmarks[0][:33]):
            seq[i] = [lm.x, lm.y, lm.z]

    if hand_res.hand_landmarks and hand_res.handedness:
        for hand_lms, handedness in zip(hand_res.hand_landmarks, hand_res.handedness):
            label = handedness[0].category_name
            offset = 33 if label == "Left" else 54
            for i, lm in enumerate(hand_lms[:21]):
                seq[offset + i] = [lm.x, lm.y, lm.z]

    left_sh, right_sh = seq[11], seq[12]
    center = (left_sh + right_sh) / 2.0
    scale = np.linalg.norm(left_sh - right_sh)
    if scale < 1e-5:
        scale = 1.0

    mask = np.any(seq != 0, axis=1, keepdims=True)
    seq = np.where(mask, (seq - center) / scale, 0.0)
    return seq.flatten(), hand_res

def process_video_stream(cap, conf_threshold, mirror=False):
    col1, col2 = st.columns([2, 1])
    frame_window = col1.empty()
    pred_box = col2.empty()
    fps_box = col2.empty()

    sequence_buffer = deque(maxlen=30)
    pred_history = deque(maxlen=5)
    frame_count = 0
    current_word = "Waiting for sign..."
    current_conf = 0.0

    while cap.isOpened():
        start_t = time.time()
        ret, frame = cap.read()
        if not ret:
            break

        if mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape

        keypoints, hand_res = extract_and_normalize(rgb)
        sequence_buffer.append(keypoints)
        frame_count += 1

        if hand_res.hand_landmarks:
            for hand_lms in hand_res.hand_landmarks:
                for lm in hand_lms:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(rgb, (cx, cy), 4, (0, 255, 128), -1)

        if len(sequence_buffer) == 30 and frame_count % 5 == 0:
            inp = np.expand_dims(np.array(sequence_buffer, dtype=np.float32), axis=0)
            probs = model.predict(inp, verbose=0)[0]
            top_idx = int(np.argmax(probs))
            conf = float(probs[top_idx])

            if conf >= conf_threshold:
                pred_history.append(le.classes_[top_idx])
                current_word = Counter(pred_history).most_common(1)[0][0]
                current_conf = conf

        fps = 1.0 / max(time.time() - start_t, 1e-5)
        frame_window.image(rgb, channels="RGB")
        pred_box.metric("Predicted ISL Word", current_word.upper(), f"{current_conf*100:.1f}% confidence")
        fps_box.metric("Inference Speed", f"{fps:.1f} FPS")

    cap.release()

# Sidebar controls
mode = st.sidebar.radio("Input Mode", ["Upload Video File", "Live Webcam"])
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.50, 0.95, 0.65, 0.05)
st.sidebar.write("**Trained Words:**", ", ".join(le.classes_))

if mode == "Upload Video File":
    uploaded_video = st.file_uploader("Upload an ISL sign video (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_video.read())
        cap = cv2.VideoCapture(tfile.name)
        process_video_stream(cap, conf_threshold, mirror=False)
else:
    run_cam = st.sidebar.toggle("Start Webcam", value=False)
    if not run_cam:
        st.info("Click **Start Webcam** in the left sidebar or switch to **Upload Video File** to test with a video clip.")
    else:
        cap = cv2.VideoCapture(0)
        process_video_stream(cap, conf_threshold, mirror=True)

