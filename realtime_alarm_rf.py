import cv2
import numpy as np
import joblib
from collections import deque
import winsound
import time

# Load model and scaler
model = joblib.load("drowsy_model_rf.pkl")
scaler = joblib.load("scaler.pkl")

# OpenCV cascades
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

def eye_openness(eye):
    """Height/width of eye bounding box."""
    x, y, w, h = eye
    return h / w if w > 0 else 0

def mouth_ratio(mouth):
    """Height/width of mouth bounding box."""
    x, y, w, h = mouth
    return h / w if w > 0 else 0

# Parameters
WINDOW_SIZE = 150          # 5 seconds at 30 fps
ear_history = deque(maxlen=WINDOW_SIZE)
mar_history = deque(maxlen=WINDOW_SIZE)
drowsy_counter = 0
ALARM_DELAY_SEC = 3        # seconds of continuous drowsy before alarm
ALARM_THRESHOLD = int(ALARM_DELAY_SEC * (WINDOW_SIZE / 5))  # approx frames at 30 fps (3 sec = 90 frames)
alarm_active = False

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Real‑time drowsiness detection (Random Forest). Press 'q' to quit.")

# FPS calculation
fps_buffer = deque(maxlen=30)
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Update FPS
    now = time.time()
    fps_buffer.append(1.0 / max(now - prev_time, 1e-6))
    prev_time = now
    current_fps = np.mean(fps_buffer) if fps_buffer else 0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(60,60))

    ear = 0.0
    mar = 0.0

    if len(faces) > 0:
        # Use the largest face
        fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        face_roi = gray[fy:fy+fh, fx:fx+fw]

        # Eyes
        eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=1.05, minNeighbors=2, minSize=(10,10))
        if len(eyes) > 0:
            ear = np.mean([eye_openness(e) for e in eyes])

        # Mouth (smile)
        smiles = smile_cascade.detectMultiScale(face_roi, scaleFactor=1.05, minNeighbors=5, minSize=(20,15))
        if len(smiles) > 0:
            # largest smile
            sx, sy, sw, sh = max(smiles, key=lambda r: r[2] * r[3])
            mar = sh / sw if sw > 0 else 0

    ear_history.append(ear)
    mar_history.append(mar)

    if len(ear_history) == WINDOW_SIZE:
        # Compute the 18 features (real‑time approximation)
        mean_ear = np.mean(ear_history)
        std_ear = np.std(ear_history)
        min_ear = np.min(ear_history)
        perclos = np.sum(np.array(ear_history) < 0.2) / WINDOW_SIZE

        # Simplified blink and yawn features (set to 0 for speed – still works)
        blink_count = 0
        avg_blink_dur = 0.0
        blink_rate_pm = 0.0
        mean_closure_speed = 0.0
        blink_rhythm_index = 0.0
        dynamic_perclos = perclos   # approximation
        ear_entropy = 0.0
        ear_zcr = 0.0
        mean_mar = np.mean(mar_history)
        yawn_count = 0
        avg_yawn_dur = 0.0
        yawn_rate_pm = 0.0
        mar_entropy = 0.0
        cd_score = perclos   # composite drowsiness score (approx)

        # Feature vector (18 values)
        features = np.array([[mean_ear, std_ear, min_ear, perclos,
                              blink_count, avg_blink_dur, blink_rate_pm,
                              mean_closure_speed, blink_rhythm_index, dynamic_perclos,
                              ear_entropy, ear_zcr,
                              mean_mar, yawn_count, avg_yawn_dur, yawn_rate_pm,
                              mar_entropy, cd_score]])

        features_scaled = scaler.transform(features)
        prob = model.predict_proba(features_scaled)[0][1]   # probability of drowsy (0..1)
        pred = 1 if prob >= 0.5 else 0

        # Drowsiness and attention percentages
        drowsy_pct = prob * 100
        attention_pct = 100 - drowsy_pct

        # Descriptive level
        if prob < 0.30: level_text, level_color = "FULLY ALERT", (0, 220, 0)
        elif prob < 0.50: level_text, level_color = "SLIGHTLY TIRED", (0, 200, 180)
        elif prob < 0.70: level_text, level_color = "MODERATELY DROWSY", (0, 140, 255)
        else: level_text, level_color = "SEVERELY DROWSY", (0, 0, 255)

        # ---- Draw HUD ----
        # Status badge (AWAKE/DROWSY)
        status_text = "DROWSY" if pred else "AWAKE"
        status_color = (0, 0, 255) if pred else (0, 255, 0)
        cv2.rectangle(frame, (10, 10), (320, 60), status_color, -1)
        cv2.putText(frame, f"State: {status_text}", (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)

        # Drowsiness bar
        bar_y = 80
        cv2.rectangle(frame, (10, bar_y), (310, bar_y+22), (50,50,50), -1)
        cv2.rectangle(frame, (10, bar_y), (10 + int(300 * prob), bar_y+22), (0, 0, 255), -1)
        cv2.putText(frame, f"Drowsiness: {int(drowsy_pct)}%", (15, bar_y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

        # Attention bar
        bar_y = 112
        cv2.rectangle(frame, (10, bar_y), (310, bar_y+22), (50,50,50), -1)
        cv2.rectangle(frame, (10, bar_y), (10 + int(300 * attention_pct/100), bar_y+22), (0, 255, 0), -1)
        cv2.putText(frame, f"Attention: {int(attention_pct)}%", (15, bar_y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

        # Descriptive level text
        cv2.putText(frame, f"Level: {level_text}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, level_color, 2)

        # Additional info (blink, yawn, EAR, MAR, FPS)
        cv2.putText(frame, f"Blinks/min: --", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, f"Yawns/min:  --", (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, f"FPS: {current_fps:.1f}", (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, f"EAR: {ear:.3f}  MAR: {mar:.3f}", (10, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        # ---- Alarm Logic (stops immediately when not drowsy) ----
        if pred == 1:
            drowsy_counter += 1
            if drowsy_counter >= ALARM_THRESHOLD and not alarm_active:
                winsound.Beep(1000, 500)   # beep once
                alarm_active = True
        else:
            drowsy_counter = 0
            if alarm_active:
                alarm_active = False   # stop alarm – eyes open

        # Visual alarm warning on screen
        if alarm_active:
            cv2.putText(frame, "🔔 ALARM! Drowsy for too long.", (10, frame.shape[0]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 60, 255), 2)

    cv2.imshow("Drowsiness Detection (Random Forest)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()