import cv2
import numpy as np
import mediapipe as mp
import time
from keras.models import load_model
from keras.utils import img_to_array
from pygame import mixer

# --- 1. INISIALISASI AUDIO & MODEL ---
mixer.init()
model = load_model("keras_Model.h5", compile=False)
class_names = ["SELAMAT", "BERJUANG", "SUKSES"]
last_predicted_class = None

# --- 2. INISIALISASI MEDIAPIPE TASKS ---
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

latest_result = None
def result_callback(result, output_image, timestamp_ms):
    global latest_result
    latest_result = result

# Pastikan file 'hand_landmarker.task' ada di folder ini
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.LIVE_STREAM,
    num_hands=2, # Fokus 1 tangan agar klasifikasi lebih stabil
    result_callback=result_callback
)

# Struktur garis tangan
HAND_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12), (9,13), (13,14), (14,15),
    (15,16), (13,17), (17,18), (18,19), (19,20), (0,17)
]

# --- 3. PROSES KAMERA ---
cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        success, frame = cap.read()
        if not success: break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # A. PROSES MEDIAPIPE (Visualization)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        timestamp = int(time.time() * 1000)
        landmarker.detect_async(mp_image, timestamp)

        # B. PREPROCESSING UNTUK MODEL KERAS
        # Kita ambil frame asli untuk diprediksi oleh model Keras
        image_keras = cv2.resize(frame, (224, 224))
        image_keras = cv2.cvtColor(image_keras, cv2.COLOR_BGR2RGB)
        normalized_array = (image_keras.astype(np.float32) / 127.5) - 1
        normalized_array = img_to_array(normalized_array)
        normalized_array = np.expand_dims(normalized_array, axis=0)

        # C. PREDIKSI KERAS
        prediction = model.predict(normalized_array, verbose=0) # verbose=0 agar terminal bersih
        index = np.argmax(prediction)
        class_name = class_names[index]
        confidence_score = prediction[0][index]

        # D. LOGIKA AUDIO
        if confidence_score > 0.95 and class_name != last_predicted_class:
            try:
                mixer.music.load(f"{class_name}.mp3")
                mixer.music.play()
                last_predicted_class = class_name
            except:
                print(f"File {class_name}.mp3 tidak ditemukan")

        # E. GAMBAR SKELETON (Jika tangan terdeteksi)
        if latest_result and latest_result.hand_landmarks:
            for landmarks in latest_result.hand_landmarks:
                # Gambar Garis
                for start_idx, end_idx in HAND_CONNECTIONS:
                    p1 = landmarks[start_idx]
                    p2 = landmarks[end_idx]
                    cv2.line(frame, (int(p1.x * w), int(p1.y * h)), 
                             (int(p2.x * w), int(p2.y * h)), (255, 255, 255), 2)
                # Gambar Titik
                for lm in landmarks:
                    cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), -1)

        # F. TAMPILKAN INFO PREDIKSI DI LAYAR
        color = (0, 255, 0) if confidence_score > 0.95 else (0, 0, 255)
        text = f"{class_name} ({int(confidence_score*100)}%)"
        cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Hand Sign AI", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
mixer.quit()