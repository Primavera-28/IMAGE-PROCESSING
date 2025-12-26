import cv2
import numpy as np
from keras.models import load_model
from keras.utils import img_to_array
from pygame import mixer

# --- 1. INISIALISASI AUDIO ---
mixer.init()

# --- 2. PERSIAPAN MODEL AI ---
# Memuat model yang sudah dilatih (pastikan file .h5 ada di folder yang sama)
model = load_model("keras_Model.h5", compile=False)

# Daftar label/kategori sesuai urutan saat training
class_names = ["SELAMAT", "BERJUANG", "SUKSES"]

# --- 3. PERSIAPAN KAMERA ---
cap = cv2.VideoCapture(0)

# Variabel pembantu untuk menyimpan status terakhir agar suara tidak berulang terus-menerus
last_predicted_class = None

# Replace this with the path to your image
while True:
    _, img = cap.read() # Mengambil gambar dari kamera

    # --- 4. PREPROCESSING (Pengolahan Gambar) ---
    image = cv2.resize(img, (224, 224))# Menyamakan ukuran gambar dengan standar input model (224x224)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)# Mengubah format warna dari BGR ke RGB
    normalized_image_array = (image.astype(np.float32) / 127.5) - 1 # Normalisasi nilai pixel menjadi rentang -1 sampai 1

    # --- 5. PROSES PREDIKSI ---
    normalized_image_array = img_to_array(normalized_image_array) # Mengubah gambar menjadi format array yang dipahami Keras
    normalized_image_array = np.expand_dims(normalized_image_array, axis=0) # Menambah dimensi batch (dari 3 dimensi jadi 4 dimensi)
    prediction = model.predict(normalized_image_array) # Melakukan prediksi menggunakan model
    index = np.argmax(prediction) # Mencari indeks dengan nilai probabilitas tertinggi
    class_name = class_names[index]
    confidence_score = prediction[0][index] # Mengambil skor keyakinan (confidence score)

    # 3. LOGIKA PEMUTAR AUDIO
    # Hanya bersuara jika keyakinan > 95% dan label baru terdeteksi
    if confidence_score > 0.95:
        if class_name != last_predicted_class:
            try:
                # Memutar file sesuai nama class (contoh: SELAMAT.mp3)
                mixer.music.load(f"{class_name}.mp3")
                mixer.music.play()
                print(f"Memutar suara: {class_name}.mp3")
            except Exception as e:
                print(f"File {class_name}.mp3 tidak ditemukan!")
            
            last_predicted_class = class_name # Simpan status label terakhir
   
    # Print prediction and confidence score
    #print("Class:", class_name, end="")
    #print("Confidence Score:", confidence_score)

    # --- 7. TAMPILAN VISUAL (OpenCV) ---
    # Membalik gambar agar seperti cermin
    img = cv2.flip(img, 1)
    # Menambahkan teks hasil prediksi di atas jendela video
    cv2.putText(img, f"{class_name} {confidence_score:.2f}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    # Menampilkan hasil ke layar
    cv2.imshow("prediction", img) #menampilkan gambar
    if cv2.waitKey(1) & 0xFF == ord('q'): #close window tekan "q"
            break
    
# --- 8. MEMBERSIHKAN RESOURCE ---
cap.release()
cv2.destroyAllWindows()
mixer.quit()