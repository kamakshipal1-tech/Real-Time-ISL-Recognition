Real-Time Indian Sign Language (ISL) Word Recognition

An end-to-end dynamic Indian Sign Language (ISL) word-recognition pipeline built with MediaPipe Holistic, a regularized 1D-CNN + BiLSTM sequence classifier, and an interactive Streamlit web application supporting both real-time webcam inference and video file uploads.

App Link: https://real-time-isl-recognition-cruzh23bjlevuxwofolrer.streamlit.app/

Problem Statement & Approach

Static sign language classifiers (such as alphabet-only datasets) fail to capture temporal motion, while raw frame-based CNNs are computationally heavy and sensitive to background lighting and camera distance.
To solve this, this system extracts 75 upper-body and hand 3D keypoints (pose, left_hand, right_hand) per frame, applies shoulder-midpoint centering and shoulder-width scale normalization, and models temporal dynamics across 30-frame windows using a 1D-CNN + Bidirectional LSTM network.

System Architecture

text
Video / Webcam Stream
       │
       ▼
MediaPipe Tasks (PoseLandmarker + HandLandmarker)
  └─ Extracts 75 3D landmarks (33 Pose + 21 Left Hand + 21 Right Hand = 225 features/frame)
       │
       ▼
Spatial & Scale Normalization + 30-Frame Sliding Window Buffer
  └─ Centers coordinates around shoulder midpoint & scales by shoulder Euclidean distance
       │
       ▼
1D-CNN + BiLSTM Sequence Classifier
  └─ Conv1D (96 filters) → SpatialDropout1D → BiLSTM (96) → BiLSTM (48) → Dense (96) → Softmax (30 classes)
       │
       ▼
Temporal Smoothing & Confidence Thresholding (Streamlit UI)
  └─ Majority vote across recent predictions above threshold (15+ FPS inference)
Use code with caution.

Dataset & Preprocessing

• Dataset: Pre-extracted MediaPipe Holistic landmarks derived from the AI4Bharat INCLUDE Indian Sign Language dataset (30 dynamic word classes, including good, bad, happy, healthy, tall, short, hot, cool, fast, slow, location, trainstation, etc.).
• Feature Engineering:
	• Filtered out 478 facial mesh points to focus on the 75 upper-body and dual-hand landmarks ((30, 225) input tensor per clip), critical for two-handed ISL gestures.
	• Imputed missing/occluded hand detections (NaN → 0.0) with zero-mask preservation during normalization.
• Regularization & Generalization:
	• Identified overfitting when scaling unregularized training from 50 to 100 epochs (validation accuracy dropped from 86.0% to 82.0%).
	• Mitigated overfitting using on-the-fly 3D Gaussian coordinate jitter, random scale augmentation (0.9x–1.1x), SpatialDropout1D, L2 kernel regularization, and a CosineDecay learning-rate schedule.

Benchmark Results

Models were evaluated on a stratified hold-out test split across all 30 ISL word classes:

Model	Input Representation	Test Accuracy	Macro F1-Score
Random Forest (Baseline)
	Flattened Normalized Keypoints (6,750-D)	[XX.X]%	[XX.X]%
1D-CNN + BiLSTM (Unregularized, 100 epochs)
	Temporal Sequence (30 × 225)	82.0%	[XX.X]%
1D-CNN + BiLSTM (Regularized + Augmentation)
	Temporal Sequence (30 × 225)	[XX.X]%	[XX.X]%

Benchmark ResultsExport to Sheets

Training Curves & Confusion Matrix
<img width="2800" height="1000" alt="benchmark_results" src="https://github.com/user-attachments/assets/78e97063-6f48-4c68-abd6-3071c7363697" />

Project Structure

Show Code
Download diagram SVG

Quickstart


1. Clone the Repository

bash
git clone https:// github.com cd Real-Time-ISL-Recognition

2. Install Dependencies

bash
pip install -r requirements.txt
Use code with caution.

3. Run the Streamlit Application

bash
streamlit run app.py
Use code with caution.
Note: On first launch, app.py automatically downloads Google's official pose_landmarker_lite.task and hand_landmarker.task models.

Tech Stack

• Deep Learning & ML: TensorFlow / Keras, Scikit-Learn
• Computer Vision & Keypoint Extraction: MediaPipe Tasks API (PoseLandmarker, HandLandmarker), OpenCV
• Deployment & Visualization: Streamlit, NumPy, Pandas, Matplotlib, Seaborn

Future Improvements

• Export to ONNX / TensorRT: Quantize the BiLSTM model with onnxruntime to reduce CPU inference latency even further.
• Signer-Independent Cross-Validation: Benchmark generalization across completely unseen signers using GroupKFold splits.
• Continuous Sentence Recognition: Integrate Connectionist Temporal Classification (CTC) loss to decode unsegmented multi-word ISL sentences.
