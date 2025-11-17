from flask import Flask, render_template, request, jsonify, send_from_directory
import cv2
import numpy as np
import joblib
import os
import base64
import time
def ekstrak_fitur_warna(gambar_input, is_file=True):
    """Ekstraksi fitur warna HSV + RGB dari gambar apel"""
    gambar = None
    if is_file:
        if not os.path.exists(gambar_input):
            return None, "File not found"
        gambar = cv2.imread(gambar_input)
    else:
        gambar = gambar_input

    if gambar is None:
        return None, "Failed to load image"

    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)
    
    # --- Gunakan rentang HSV yang lebih luas seperti di train.py untuk segmentasi awal ---
    # Ini memastikan kita bisa menangkap berbagai variasi warna apel
    lower_bound = np.array([0, 40, 50])  # Hue 0-180, Saturation min 40, Value min 50
    upper_bound = np.array([180, 255, 255])

    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    
    # Operasi morfologi untuk membersihkan mask
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Temukan kontur di mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter kontur: Hanya ambil kontur yang cukup besar (lebih fleksibel)
    min_area_threshold = gambar.shape[0] * gambar.shape[1] * 0.01 # Minimal 1% dari total area gambar
    max_area_threshold = gambar.shape[0] * gambar.shape[1] * 0.95 # Maksimal 95% (menghindari background)
    
    # Temukan kontur terbesar (ini mungkin apelnya)
    largest_contour = None
    max_area = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > max_area and area > min_area_threshold and area < max_area_threshold:
            max_area = area
            largest_contour = contour
    
    if largest_contour is None:
        # Jika tidak ada kontur yang cukup besar, kita asumsikan bukan apel
        print("Tidak ada objek yang terdeteksi dengan ukuran yang signifikan.")
        return None, "Bukan Buah Apel - Tidak ada objek apel yang terdeteksi"

    # VALIDASI BENTUK: Apel biasanya berbentuk bulat/mendekati lingkaran (lebih fleksibel)
    # Hitung circularity (kebulatan)
    area = cv2.contourArea(largest_contour)
    perimeter = cv2.arcLength(largest_contour, True)
    if perimeter == 0:
        print("Kontur tidak valid (perimeter = 0)")
        return None, "Bukan Buah Apel - Objek tidak valid"
    
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    # Circularity = 1 untuk lingkaran sempurna, semakin kecil semakin tidak bulat
    # Longgarkan threshold: apel yang tidak sempurna bulat masih bisa diterima
    if circularity < 0.25:
        print(f"Objek tidak berbentuk bulat (circularity: {circularity:.2f})")
        return None, "Bukan Buah Apel - Objek tidak berbentuk bulat seperti apel"
    
    # VALIDASI RASIO ASPEK: Apel biasanya memiliki rasio aspek mendekati 1 (lebih fleksibel)
    x, y, w, h = cv2.boundingRect(largest_contour)
    aspect_ratio = float(w) / h if h > 0 else 0
    # Longgarkan rasio aspek: apel yang sedikit memanjang atau terpotong masih bisa diterima
    if aspect_ratio < 0.4 or aspect_ratio > 2.0:
        print(f"Rasio aspek tidak sesuai apel (aspect_ratio: {aspect_ratio:.2f})")
        return None, "Bukan Buah Apel - Bentuk objek tidak sesuai dengan apel"

    # Buat mask baru hanya untuk kontur terbesar
    final_mask = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(final_mask, [largest_contour], -1, 255, -1) # Gambar kontur ke mask baru

    # Ekstrak fitur HSV dari area kontur terbesar
    mean_hsv = cv2.mean(hsv, mask=final_mask)
    
    # TAMBAHAN: Ekstrak fitur RGB dari area yang sama
    mean_bgr = cv2.mean(gambar, mask=final_mask)  # OpenCV uses BGR
    
    # VALIDASI WARNA: Validasi yang lebih ketat untuk apel
    h_value = mean_hsv[0]
    s_value = mean_hsv[1]
    v_value = mean_hsv[2]
    
    # Validasi Saturation dan Value: harus cukup tinggi (tidak terlalu pucat/gelap)
    if s_value < 20 or v_value < 30:
        print(f"Warna terlalu pucat/gelap (S: {s_value:.1f}, V: {v_value:.1f})")
        return None, "Bukan Buah Apel - Warna objek terlalu pucat atau gelap"
    
    # VALIDASI HUE LEBIH FLEKSIBEL UNTUK APEL
    # Apel punya banyak variasi warna: merah, kuning, hijau, orange
    # Hanya tolak warna yang jelas bukan apel (cyan, blue, purple gelap)
    is_valid_apple_hue = not (h_value >= 90 and h_value <= 150)  # Tolak cyan-blue-purple
    
    if not is_valid_apple_hue:
        print(f"Hue tidak sesuai apel (H: {h_value:.1f}) - Warna biru/ungu")
        return None, "Bukan Buah Apel - Warna tidak sesuai dengan warna apel"
    
    # Validasi saturation: apel harus punya warna yang cukup jenuh
    # Turunkan threshold untuk menerima lebih banyak variasi apel
    if s_value < 30:  # Turunkan dari 40 ke 30
        print(f"Saturation terlalu rendah untuk apel (S: {s_value:.1f})")
        return None, "Bukan Buah Apel - Warna kurang jenuh untuk apel"
    
    # GABUNGKAN FITUR HSV + RGB (6 fitur total)
    # BGR -> RGB: [B, G, R] -> [R, G, B]
    fitur_gabungan = [
        mean_hsv[0],  # H (Hue)
        mean_hsv[1],  # S (Saturation)
        mean_hsv[2],  # V (Value)
        mean_bgr[2],  # R (Red) - BGR index 2
        mean_bgr[1],  # G (Green) - BGR index 1
        mean_bgr[0]   # B (Blue) - BGR index 0
    ]
    
    return fitur_gabungan, "Success"


# --- Inisialisasi Flask ---
app = Flask(__name__)

# Konfigurasi
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# --- Muat Model (Load Model) ---
try:
    model = joblib.load("model.joblib")
    inv_label_map = joblib.load("label_map.joblib")
    print("Model dan label map berhasil dimuat.")
except FileNotFoundError:
    print("="*50)
    print("Error: 'model.joblib' atau 'label_map.joblib' tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan 'train.py' terlebih dahulu.")
    print("="*50)
    exit()

# --- Rute Halaman Utama ---
@app.route('/')
def index():
    # Menampilkan file 'index.html' dari folder 'templates'
    return render_template('index.html')

# --- Rute untuk Prediksi dari UPLOAD FILE ---
@app.route('/predict_upload', methods=['POST'])
def predict_upload():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'Tidak ada file terkirim'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'File tidak dipilih'})

    if file:
        # Simpan file sementara
        filename = f"upload_{int(time.time())}_{file.filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # 1. Ekstrak fitur dari file yang di-upload
        fitur, status = ekstrak_fitur_warna(file_path, is_file=True)
        
        if fitur is None:
            # Jika tidak ada apel yang terdeteksi, berikan pesan khusus
            return jsonify({
                'success': True, 
                'prediction': 'Bukan Buah Apel', 
                'message': status, 
                'original_image': f'/static/uploads/{filename}'
            })

        # 2. Lakukan Prediksi
        fitur_2d = np.array(fitur).reshape(1, -1)
        
        # Validasi prediksi: cek apakah model yakin dengan prediksinya
        confidence = None
        try:
            # Coba gunakan predict_proba jika tersedia untuk validasi confidence
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(fitur_2d)[0]
                max_confidence = np.max(proba)
                confidence = max_confidence
                # Jika confidence terlalu rendah (< 0.3), mungkin bukan apel
                # Threshold diturunkan karena model sudah dilatih dengan data apel
                if max_confidence < 0.3:
                    return jsonify({
                        'success': True, 
                        'prediction': 'Bukan Buah Apel', 
                        'message': 'Tingkat keyakinan deteksi terlalu rendah',
                        'confidence': max_confidence,
                        'original_image': f'/static/uploads/{filename}'
                    })
            
            pred_numeric = model.predict(fitur_2d)[0]
            pred_teks = inv_label_map[pred_numeric]
        except Exception as e:
            print(f"Error saat prediksi: {e}")
            return jsonify({
                'success': True, 
                'prediction': 'Bukan Buah Apel', 
                'message': 'Gagal memproses prediksi',
                'original_image': f'/static/uploads/{filename}'
            })

        # 3. Kembalikan hasil
        return jsonify({
            'success': True, 
            'prediction': pred_teks,
            'message': 'Success',
            'confidence': confidence,
            'original_image': f'/static/uploads/{filename}'
        })

# --- Rute untuk Prediksi dari WEBCAM ---
@app.route('/predict_webcam', methods=['POST'])
def predict_webcam():
    data = request.json
    if 'image' not in data:
        return jsonify({'success': False, 'error': 'Tidak ada data gambar webcam'})

    # Decode gambar base64 dari JavaScript
    try:
        img_data_b64 = data['image'].split(',')[1] # Ambil data base64-nya saja
        img_data_bytes = base64.b64decode(img_data_b64)
        np_arr = np.frombuffer(img_data_bytes, np.uint8)
        gambar = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Error decoding base64: {e}")
        return jsonify({'success': False, 'error': 'Gagal decode gambar webcam'})

    # 1. Ekstrak fitur (is_file=False karena kita mengirim data gambar)
    fitur, status = ekstrak_fitur_warna(gambar, is_file=False)
    
    if fitur is None:
        # Jika tidak ada apel yang terdeteksi, berikan pesan khusus
        return jsonify({
            'success': True, 
            'prediction': 'Bukan Buah Apel', 
            'message': status
        })

    # 2. Lakukan Prediksi
    fitur_2d = np.array(fitur).reshape(1, -1)
    
    # Validasi prediksi: cek apakah model yakin dengan prediksinya
    confidence = None
    try:
        # Coba gunakan predict_proba jika tersedia untuk validasi confidence
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(fitur_2d)[0]
            max_confidence = np.max(proba)
            confidence = max_confidence
            # Jika confidence terlalu rendah (< 0.3), mungkin bukan apel
            # Threshold diturunkan karena model sudah dilatih dengan data apel
            if max_confidence < 0.3:
                return jsonify({
                    'success': True, 
                    'prediction': 'Bukan Buah Apel', 
                    'message': 'Tingkat keyakinan deteksi terlalu rendah',
                    'confidence': max_confidence
                })
        
        pred_numeric = model.predict(fitur_2d)[0]
        pred_teks = inv_label_map[pred_numeric]
    except Exception as e:
        print(f"Error saat prediksi: {e}")
        return jsonify({
            'success': True, 
            'prediction': 'Bukan Buah Apel', 
            'message': 'Gagal memproses prediksi'
        })

    # 3. Kembalikan hasil
    return jsonify({
        'success': True, 
        'prediction': pred_teks, 
        'message': 'Success',
        'confidence': confidence
    })

# Rute untuk menyajikan gambar yang di-upload
@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Menjalankan server
if __name__ == '__main__':
    app.run(debug=True)