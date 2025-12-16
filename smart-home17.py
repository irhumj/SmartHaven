import requests
import cv2
import numpy as np
import sqlite3
import pandas as pd
from datetime import datetime
from ultralytics import YOLO
from sklearn.ensemble import RandomForestClassifier
import RPi.GPIO as GPIO
import time
import os

# --- GPIO Setup ---
LED_PIN = 3
GPIO.setmode(GPIO.BOARD)
GPIO.setup(LED_PIN, GPIO.OUT)

# --- YOLOv8 Model ---
model = YOLO("runs/detect/train/weights/best.pt")

# --- SQLite Setup ---
conn = sqlite3.connect("human_behavior.db")
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS behavior_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        hour INTEGER,
        motion_level REAL,
        people_count INTEGER,
        human_detected INTEGER,
        model_prediction INTEGER,
        light_status INTEGER
    )
""")
conn.commit()

# --- CSV for Supervised Learning ---
CSV_FILE = "labeled_behavior_data.csv"
if not os.path.exists(CSV_FILE):
    df = pd.DataFrame(columns=["hour", "motion_level", "people_count", "label"])
    df.to_csv(CSV_FILE, index=False)

# --- Load CSV for Initial Training ---
df = pd.read_csv(CSV_FILE)
X_train = df[["hour", "motion_level", "people_count"]].values.tolist()
y_train = df["label"].tolist()

# --- ML Setup ---
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
if len(X_train) >= 50:
    rf_model.fit(X_train, y_train)

# --- Parameters ---
min_samples_to_train = 50
no_human_counter = 0
no_human_limit = 10
light_on = False

# --- Helper to sync light status from backend ---
def get_light_status_from_backend(home_id):
    try:
        response = requests.get(f"https://fyp-backend-rbfq.onrender.com/api/light-status/{home_id}")
        if response.status_code == 200:
            return response.json().get("light", False)
        else:
            print(f"[⚠️] Failed to fetch light status: {response.status_code}")
    except Exception as e:
        print(f"[⚠️] Error fetching light status: {e}")
    return False

# --- Camera Setup ---
cap = cv2.VideoCapture(0)
prev_gray = None

# --- Time Tracking for Sync ---
last_sync_time = time.time()
sync_interval = 1 # seconds
home_id = "pbNadkw4EVmaqn3SxQ43"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("[❌] Failed to grab frame.")
        break

    # --- Sync Firebase Light Status ---
    if time.time() - last_sync_time > sync_interval:
        backend_light_status = get_light_status_from_backend(home_id)
        if backend_light_status != light_on:
            GPIO.output(LED_PIN, GPIO.HIGH if backend_light_status else GPIO.LOW)
            light_on = backend_light_status
            print(f"[🔄] Synced light to: {'ON' if light_on else 'OFF'}")
        last_sync_time = time.time()

    # --- YOLO Human Detection ---
    results = model(frame)
    people_count = sum(len(result.boxes.cls) for result in results)
    human_detected = int(people_count > 0)

    # --- Time Feature ---
    hour = datetime.now().hour

    # --- Motion Detection ---
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (21, 21), 0)
    motion_level = 0
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, blurred)
        thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
        motion_level = np.sum(thresh) / 255
    prev_gray = blurred

    # --- Feature Vector ---
    feature = [hour, motion_level, people_count]

    # --- Predict using ML ---
    if len(X_train) >= min_samples_to_train:
        model_prediction = rf_model.predict([feature])[0]
    else:
        model_prediction = human_detected  # fallback

    # --- Smart Light Control ---
    if model_prediction:
        no_human_counter = 0
        if not light_on:
            GPIO.output(LED_PIN, GPIO.HIGH)
            light_on = True
        try:
            payload = {"home_id": home_id}
            response = requests.post("https://fyp-backend-rbfq.onrender.com/api/send-noti", json=payload)
            if response.status_code == 200:
                print("[📩] Notification API successfully called.")
            else:
                print(f"[⚠️] Error sending notification: {response.status_code}")
        except Exception as e:
            print(f"[⚠️] Failed to call notification API: {e}")
    else:
        no_human_counter += 1
        if no_human_counter > no_human_limit and light_on:
            GPIO.output(LED_PIN, GPIO.LOW)
            light_on = False

    # --- Logging to DB ---
    cursor.execute("""
        INSERT INTO behavior_log (timestamp, hour, motion_level, people_count, human_detected, model_prediction, light_status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        hour,
        motion_level,
        people_count,
        human_detected,
        model_prediction,
        int(light_on)
    ))
    conn.commit()

    # --- Save to CSV (for labeling later) ---
    new_data = pd.DataFrame([[hour, motion_level, people_count, human_detected]], columns=["hour", "motion_level", "people_count", "label"])
    new_data.to_csv(CSV_FILE, mode='a', header=False, index=False)

    # --- Update in-memory data and retrain ---
    X_train.append(feature)
    y_train.append(human_detected)
    if len(X_train) >= min_samples_to_train:
        rf_model.fit(X_train, y_train)

    # --- Show Frame ---
    annotated_frame = results[0].plot()
    cv2.imshow("Smart Human Detection", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()
GPIO.cleanup()
conn.close()
print("[✔] System shut down successfully.")
