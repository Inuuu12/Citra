import cv2
import numpy as np
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
import joblib # Library untuk menyimpan model
import time

def ekstrak_fitur_warna(gambar_input, is_file=True):
    """
    Fungsi ini membaca gambar, mencoba melakukan segmentasi untuk menemukan apel,
    dan mengekstrak nilai rata-rata H, S, V dari apel tersebut.
    Mengembalikan None jika tidak ada objek apel yang terdeteksi secara meyakinkan.
    """
    gambar = None
    if is_file:
        if not os.path.exists(gambar_input):
            print(f"Error: File tidak ditemukan di {gambar_input}")
            return None, "File not found" # Mengembalikan string error
        gambar = cv2.imread(gambar_input)
    else:
        gambar = gambar_input # Asumsi ini adalah gambar yg sudah dibaca cv2

    if gambar is None:
        print(f"Gagal memproses gambar.")
        return None, "Failed to load image"

    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)
    
    # --- PENTING: Sesuaikan nilai ini jika perlu ---
    # Ini adalah rentang warna/saturasi yang Anda harapkan dari apel
    # Coba eksperimen dengan nilai ini
    lower_bound = np.array([0, 40, 50])  # Hue 0-180, Saturation min 40, Value min 50
    upper_bound = np.array([180, 255, 255])

    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    
    # Operasi morfologi untuk membersihkan mask
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Temukan kontur di mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter kontur: Hanya ambil kontur yang cukup besar
    min_area_threshold = gambar.shape[0] * gambar.shape[1] * 0.01 # Minimal 1% dari total area gambar
    
    # Temukan kontur terbesar (ini mungkin apelnya)
    largest_contour = None
    max_area = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > max_area and area > min_area_threshold:
            max_area = area
            largest_contour = contour
    
    if largest_contour is None:
        # Jika tidak ada kontur yang cukup besar, kita asumsikan bukan apel
        print(f"Tidak ada objek yang terdeteksi dengan ukuran yang signifikan di {gambar_input if is_file else 'webcam'}.")
        return None, "No significant object found"

    # Buat mask baru hanya untuk kontur terbesar
    final_mask = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(final_mask, [largest_contour], -1, 255, -1) # Gambar kontur ke mask baru

    # Ekstrak fitur HSV dari area kontur terbesar
    mean_hsv = cv2.mean(hsv, mask=final_mask)
    
    # Mengembalikan fitur dan pesan sukses
    return [mean_hsv[0], mean_hsv[1], mean_hsv[2]], "Success"


def load_dataset(dataset_path):
    """
    Memuat semua gambar dari folder dataset, mengekstrak fiturnya,
    dan memberi label berdasarkan nama foldernya.
    """
    print("Memulai memuat dataset dan ekstraksi fitur...")
    fitur_list = []
    label_list = []
    
    # Mendapatkan daftar nama kelas (nama folder)
    nama_kelas = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    
    if len(nama_kelas) < 2:
        print(f"Error: Dataset harus memiliki setidaknya 2 folder kelas (misal: 'mentah' dan 'matang').")
        return None, None, None

    # Membuat pemetaan label (misal: 'mentah' -> 0, 'matang' -> 1)
    label_map = {nama: i for i, nama in enumerate(nama_kelas)}
    # Kebalikannya untuk nanti (misal: 0 -> 'mentah')
    inv_label_map = {i: nama for nama, i in label_map.items()}
    
    print(f"Kelas terdeteksi: {label_map}")

    start_time = time.time()
    total_gambar = 0
    
    # Loop untuk setiap kelas (folder)
    for kelas in nama_kelas:
        folder_path = os.path.join(dataset_path, kelas)
        
        # Loop untuk setiap gambar di dalam folder kelas
        for nama_file in os.listdir(folder_path):
            file_path = os.path.join(folder_path, nama_file)
            
            # Hanya proses file gambar
            if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                total_gambar += 1
                fitur, status = ekstrak_fitur_warna(file_path, is_file=True)
                
                if fitur is not None:
                    fitur_list.append(fitur)
                    label_list.append(label_map[kelas])
                else:
                    print(f"Melewatkan {nama_file} karena: {status}")

    end_time = time.time()
    
    if total_gambar == 0:
        print(f"Error: Tidak ada gambar (.jpg, .png, .jpeg) yang ditemukan di {dataset_path}")
        return None, None, None
        
    print(f"Ekstraksi fitur selesai. {len(fitur_list)} dari {total_gambar} gambar berhasil diproses.")
    print(f"Waktu pemrosesan: {end_time - start_time:.2f} detik.")
    
    return np.array(fitur_list), np.array(label_list), inv_label_map

# --- Program Utama (Trainer) ---
if __name__ == "__main__":
    
    # 1. Tentukan path ke folder dataset Anda
    PATH_DATASET = "dataset_apel" 

    # 2. Muat dataset dan ekstrak fitur
    X, y, inv_label_map = load_dataset(PATH_DATASET)
    
    if X is None or y is None or len(X) == 0:
        print("\nGagal memuat dataset. Pastikan folder 'dataset_apel' berisi subfolder 'mentah' dan 'matang' dengan gambar di dalamnya.")
        print("Proses dihentikan.")
    else:
        # 3. Latih model
        print("\nMemulai training model...")
        model = KNeighborsClassifier(n_neighbors=3)
        model.fit(X, y)
        
        # 4. Simpan model dan label map ke file
        joblib.dump(model, "model.joblib")
        joblib.dump(inv_label_map, "label_map.joblib")
        
        print("--- Training Selesai ---")
        print("Model telah disimpan ke 'model.joblib'")
        print("Label map telah disimpan ke 'label_map.joblib'")
        print("Anda sekarang bisa menjalankan 'app.py'")