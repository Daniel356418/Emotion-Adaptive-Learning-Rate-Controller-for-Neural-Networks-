import cv2
import json
import numpy as np
import time
from keras.models import load_model
from keras.preprocessing.image import img_to_array

# -------- Neural LR imports --------
import torch
from lr_controller import LRController
# ----------------------------------

# Emotion labels (FER-2013 standard order)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Emotion → numeric weights
emotion_values = {
    'Angry': -1.0,
    'Disgust': -0.8,
    'Fear': -0.7,
    'Sad': -0.5,
    'Neutral': 0.0,
    'Happy': 1.0,
    'Surprise': 0.5
}

# ---------------- RULE-BASED LR (FALLBACK) ----------------
def adaptive_lr(smoothed_emotion, base_lr=0.01):
    if smoothed_emotion < -0.2:
        return base_lr * 0.5
    elif smoothed_emotion > 0.2:
        return base_lr * 1.5
    else:
        return base_lr
# ----------------------------------------------------------

# -------- EMA SMOOTHING SETUP --------
smoothed_score = 0.0
alpha = 0.3
CONF_THRESHOLD = 0.4

# Load face detector
face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# Load pretrained emotion model
classifier = load_model("model.h5", compile=False)

# -------- INITIALIZE NEURAL LR CONTROLLER --------
lr_model = LRController()
lr_model.eval()
# ------------------------------------------------

# ---------------- ROBUST CAMERA INITIALIZATION ----------------
def open_camera():
    # Try (index, backend) combos prioritizing DirectShow (DSHOW) for stability on Windows
    combos = [
        (0, cv2.CAP_DSHOW), # Prioritize DirectShow over MSMF
        (0, None),          # Fallback to default
        (0, cv2.CAP_MSMF),
        (1, cv2.CAP_DSHOW),
        (1, None),
    ]

    for idx, backend in combos:
        if backend is None:
            cap = cv2.VideoCapture(idx)
        else:
            cap = cv2.VideoCapture(idx, backend)

        if cap.isOpened():
            # Force stable resolution
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print(f"Camera opened with index={idx}, backend={backend}")
            return cap

    return None

cap = open_camera()

if cap is None:
    print("Error: Could not open any camera.")
    exit()

# Camera warm-up
time.sleep(2)
# --------------------------------------------------------------

base_lr = 0.01

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame capture failed")
        continue

    if frame is None or frame.size == 0:
        continue

    # -------- CLAHE PREPROCESSING --------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    # -------------------------------------

    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

        if np.sum(roi_gray) != 0:
            roi = roi_gray.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)

            prediction = classifier.predict(roi, verbose=0)[0]

            # -------- CONFIDENCE FILTER --------
            max_confidence = np.max(prediction)
            if max_confidence < CONF_THRESHOLD:
                dominant_emotion = "Neutral"
            else:
                dominant_emotion = emotion_labels[np.argmax(prediction)]
            # -----------------------------------

            # -------- Emotion score calculation --------
            emotion_score = sum(
                prob * emotion_values[label]
                for prob, label in zip(prediction, emotion_labels)
            )

            # -------- EMA SMOOTHING --------
            smoothed_score = alpha * emotion_score + (1 - alpha) * smoothed_score

            # -------- NEURAL LR CONTROLLER --------
            current_loss = 0.6
            loss_delta = -0.1

            with torch.no_grad():
                nn_input = torch.tensor(
                    [[smoothed_score, current_loss, loss_delta]],
                    dtype=torch.float32
                )
                lr_multiplier_nn = lr_model(nn_input).item()

            neural_lr = base_lr * lr_multiplier_nn
            rule_lr = adaptive_lr(smoothed_score, base_lr)

            # -------- SHARE LIVE DATA --------
            shared_data = {
                "emotion": str(dominant_emotion),
                "smoothed_emotion": float(round(smoothed_score, 2)),
                "neural_lr": float(round(neural_lr, 4)),
                "rule_lr": float(round(rule_lr, 4))
            }

            with open("shared_state.json", "w") as f:
                json.dump(shared_data, f)
            # ---------------------------------

            # -------- DISPLAY --------
            cv2.putText(frame, f"Emotion: {dominant_emotion}",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0, 255, 0), 2)

            cv2.putText(frame, f"Smoothed Emotion: {smoothed_score:.2f}",
                        (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 0, 0), 2)

            cv2.putText(frame, f"Neural LR: {neural_lr:.4f}",
                        (x, y + h + 50), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)

            cv2.putText(frame, f"Rule LR: {rule_lr:.4f}",
                        (x, y + h + 75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 0), 2)

    cv2.imshow("Emotion-Adaptive System (Stable Camera Version)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()