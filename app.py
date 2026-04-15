import os
import time
import json
import numpy as np
from datetime import datetime
import cv2
from textblob import TextBlob
import google.generativeai as genai
from flask import Flask, render_template, request, jsonify, Response
from keras.models import load_model
from keras.preprocessing.image import img_to_array

# -------- Neural LR imports --------
import torch
from lr_controller import LRController
# ----------------------------------

app = Flask(__name__)

# Configure Gemini API
genai.configure(api_key="AIzaSyBVKDVhSTaWWSxAGQHp4hMnd6joT8uBRUE")
gen_model = genai.GenerativeModel('gemini-2.5-flash')

LOG_FILE = "interaction_logs.jsonl"

# GLOBALS FOR IN-MEMORY STATE
live_state = {
    "emotion": "Unknown",
    "smoothed_emotion": 0.0,
    "neural_lr": 0.01,
    "rule_lr": 0.01
}

emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
emotion_values = {
    'Angry': -1.0, 'Disgust': -0.8, 'Fear': -0.7, 'Sad': -0.5,
    'Neutral': 0.0, 'Happy': 1.0, 'Surprise': 0.5
}
alpha = 0.3
CONF_THRESHOLD = 0.4
base_lr = 0.01

def adaptive_lr(smoothed_emotion, base_lr=0.01):
    if smoothed_emotion < -0.2:
        return base_lr * 0.5
    elif smoothed_emotion > 0.2:
        return base_lr * 1.5
    else:
        return base_lr

# Load ML models right when app runs
print("-----------------------------------------")
print("Loading HAAR Cascade & Emotion Keras Model...")
face_classifier = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
classifier = load_model("model.h5", compile=False)

print("Loading Neural LR Controller...")
lr_model = LRController()
lr_model.eval()
print("All Models Loaded Successfully!")
print("-----------------------------------------")

def open_camera():
    combos = [(0, cv2.CAP_DSHOW), (0, None), (0, cv2.CAP_MSMF), (1, cv2.CAP_DSHOW), (1, None)]
    for idx, backend in combos:
        cap = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return cap
    return None

def generate_frames():
    global live_state
    cap = open_camera()
    if cap is None:
        print("Error: Camera failed to open for Web Stream")
        return

    # warm up
    time.sleep(1)
    smoothed_score = 0.0

    while True:
        success, frame = cap.read()
        if not success or frame is None or frame.size == 0:
            time.sleep(0.1)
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

                # Confidence
                max_confidence = np.max(prediction)
                dominant_emotion = "Neutral" if max_confidence < CONF_THRESHOLD else emotion_labels[np.argmax(prediction)]

                # Score
                emotion_score = sum(prob * emotion_values[label] for prob, label in zip(prediction, emotion_labels))
                smoothed_score = alpha * emotion_score + (1 - alpha) * smoothed_score

                # Neural LR
                current_loss = 0.6
                loss_delta = -0.1
                with torch.no_grad():
                    nn_input = torch.tensor([[smoothed_score, current_loss, loss_delta]], dtype=torch.float32)
                    lr_multiplier_nn = lr_model(nn_input).item()

                neural_lr = base_lr * lr_multiplier_nn
                rule_lr = adaptive_lr(smoothed_score, base_lr)

                # UPDATE GLOBAL STATE (No JSON write needed anymore)
                live_state["emotion"] = str(dominant_emotion)
                live_state["smoothed_emotion"] = float(round(smoothed_score, 2))
                live_state["neural_lr"] = float(round(neural_lr, 4))
                live_state["rule_lr"] = float(round(rule_lr, 4))

                # DISPLAY on frame
                cv2.putText(frame, f"Emotion: {dominant_emotion}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.putText(frame, f"Smoothed: {smoothed_score:.2f}", (x, y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Yield frame as JPEG bytes to standard Flask multi-part server response
        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ----------------- FLASK LOGIC -----------------

def get_model_output():
    # Return memory
    global live_state
    return live_state

def infer_system_mode(emotion_score):
    if emotion_score < -0.5:
        return "ESCALATION"
    elif emotion_score < -0.2:
        return "EMPATHY"
    elif emotion_score > 0.2:
        return "FAST_RESPONSE"
    else:
        return "NORMAL"

def map_mode_to_strategy(system_mode):
    mapping = {
        "ESCALATION": "HUMAN_HANDOFF",
        "EMPATHY": "EMPATHY_FIRST",
        "FAST_RESPONSE": "FAST_RESOLUTION",
        "NORMAL": "NEUTRAL_SUPPORT"
    }
    return mapping.get(system_mode, "NEUTRAL_SUPPORT")

def generate_reply(strategy, user_msg, emotion_score):
    system_prompt = f"""
    You are an emotion-aware customer support chatbot.
    The user's current emotional/sentiment score is {emotion_score:.2f} (from -1.0 angry to +1.0 happy).
    Your assigned response strategy based on this emotion is: {strategy}.
    
    Strategy Guide:
    - HUMAN_HANDOFF: The user is very angry. Apologize profusely and state you are escalating to a human agent immediately. Do NOT offer to solve it yourself.
    - EMPATHY_FIRST: The user is frustrated. Start with deep empathy acknowledging their feelings before asking for details.
    - FAST_RESOLUTION: The user is happy/neutral. Be quick, efficient, and upbeat.
    - NEUTRAL_SUPPORT: Be polite and professional. Ask for more details.
    
    User says: "{user_msg}"
    
    Provide ONLY the exact text of your reply (1-3 sentences maximum). Keep it natural and conversational.
    """
    try:
        response = gen_model.generate_content(system_prompt)
        return response.text.replace('\n', ' ').strip()
    except Exception as e:
        print(f"Gemini API Error: {e}")
        if strategy == "HUMAN_HANDOFF": return "I apologize for the frustration. I am escalating this chat to a support agent."
        elif strategy == "EMPATHY_FIRST": return "I'm sorry you are dealing with this. Let's work together to figure this out."
        elif strategy == "FAST_RESOLUTION": return "Got it! I’ll help you resolve this right away."
        else: return "Thanks for reaching out. What seems to be the issue?"

def log_interaction(log_data):
    try:
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log_data) + "\n")
    except Exception as e:
        print("LOGGING ERROR:", e)

# ----------------- ROUTES -----------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    # Stream the camera processing generator
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/status")
def status():
    data = get_model_output()
    return jsonify(data)

@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json.get("message", "")

    # PART 2: COMBINE EMOTIONS
    model_data_before = get_model_output()
    facial_emotion = model_data_before.get("smoothed_emotion", 0.0)
    
    text_sentiment = TextBlob(user_msg).sentiment.polarity
    combined_score = (text_sentiment * 0.6) + (facial_emotion * 0.4)

    # PART 1: LOGIC
    system_mode = infer_system_mode(combined_score)
    strategy = map_mode_to_strategy(system_mode)
    reply = generate_reply(strategy, user_msg, combined_score)

    time.sleep(0.5)

    model_data_after = get_model_output()
    facial_emotion_after = model_data_after.get("smoothed_emotion", facial_emotion)
    combined_score_after = (text_sentiment * 0.6) + (facial_emotion_after * 0.4)
    emotion_delta = combined_score_after - combined_score

    if emotion_delta > 0: evaluation = "IMPROVED"
    elif emotion_delta < 0: evaluation = "WORSENED"
    else: evaluation = "NO_CHANGE"

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "user_message": user_msg,
        "bot_reply": reply,
        "facial_before": round(facial_emotion, 3),
        "text_sentiment": round(text_sentiment, 3),
        "combined_before": round(combined_score, 3),
        "combined_after": round(combined_score_after, 3),
        "emotion_delta": round(emotion_delta, 3),
        "system_mode": system_mode,
        "strategy": strategy,
        "evaluation": evaluation
    }
    log_interaction(log_entry)

    return jsonify({
        "reply": reply,
        "system_mode": system_mode,
        "strategy": strategy,
        "emotion_before": round(combined_score, 3),
        "emotion_after": round(combined_score_after, 3),
        "emotion_delta": round(emotion_delta, 3),
        "evaluation": evaluation,
        "emotion": model_data_after.get("emotion"),
        "smoothed_emotion": combined_score,
        "neural_lr": model_data_after.get("neural_lr")
    })

if __name__ == "__main__":
    print("Unified AI Server starting... (Navigate to http://127.0.0.1:5000)")
    # use_reloader=False is REQUIRED so we don't start the camera thread twice
    app.run(debug=True, threaded=True, use_reloader=False)
