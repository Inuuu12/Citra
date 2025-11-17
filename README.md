# 🍎 Sistem Deteksi Kematangan Apel

Aplikasi web berbasis Flask dan OpenCV untuk mendeteksi tingkat kematangan apel menggunakan Machine Learning (SVM) dengan ekstraksi fitur warna HSV.

## 📋 Fitur Lengkap

### ✅ Semua Fungsi Terintegrasi

| Fungsi Backend (app.py) | Integrasi Frontend (index.html) | Status |
|--------------------------|----------------------------------|--------|
| `/` - Halaman utama | Render template HTML | ✅ Aktif |
| `/predict_upload` - Upload file | Form upload + drag & drop | ✅ Aktif |
| `/predict_webcam` - Webcam capture | Live webcam + capture button | ✅ Aktif |
| `/static/uploads/<filename>` | Menampilkan gambar hasil | ✅ Aktif |
| `ekstrak_fitur_warna()` - Validasi bentuk | Pesan error detail di UI | ✅ Aktif |
| `ekstrak_fitur_warna()` - Validasi warna | Pesan error detail di UI | ✅ Aktif |
| Model confidence score | Tampilan persentase keyakinan | ✅ Aktif |

### 🎯 Fitur Utama

1. **Upload Gambar**
   - Drag & drop support
   - Format: PNG, JPG, JPEG
   - Maksimal size: 16MB
   - Preview gambar sebelum prediksi

2. **Webcam Real-time**
   - Akses kamera langsung dari browser
   - Capture & prediksi instant
   - Preview hasil capture

3. **Validasi Multi-layer**
   - ✅ Validasi bentuk (circularity ≥ 0.25)
   - ✅ Validasi rasio aspek (0.4 - 2.0)
   - ✅ Validasi ukuran objek (1% - 95% area)
   - ✅ Validasi warna (Saturation ≥ 20, Value ≥ 30)
   - ✅ Confidence score ML (threshold: 30%)

4. **Hasil Detail**
   - Prediksi: "Matang" / "Belum Matang" / "Bukan Buah Apel"
   - Pesan detail validasi (jika gagal)
   - Tingkat keyakinan model (confidence %)
   - Gambar original yang dianalisis

## 🚀 Cara Menjalankan

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 2. Training Model (Pertama Kali)

```powershell
python train.py
```

Output:
```
Memulai memuat dataset dan ekstraksi fitur...
Kelas terdeteksi: {'Belum Matang': 0, 'Matang': 1}
Ekstraksi fitur selesai. 139 dari 139 gambar berhasil diproses.
Model telah disimpan ke 'model.joblib'
```

### 3. Jalankan Server

```powershell
python app.py
```

### 4. Akses Aplikasi

Buka browser: **http://127.0.0.1:5000**

## 🔧 Struktur Project

```
pcd/
├── app.py                  # Flask server + API routes
├── train.py                # Script training model ML
├── model.joblib            # Model SVM terlatih
├── label_map.joblib        # Mapping label kelas
├── requirements.txt        # Python dependencies
├── dataset_apel/           # Dataset training
│   ├── Belum Matang/
│   └── Matang/
├── static/
│   ├── style.css           # Styling UI
│   └── uploads/            # Folder gambar upload
└── templates/
    └── index.html          # Frontend web app
```

## 🧠 Cara Kerja Sistem

### Training (train.py)

1. **Ekstraksi Fitur HSV**
   - Konversi BGR → HSV
   - Segmentasi objek apel (mask HSV)
   - Validasi bentuk, ukuran, warna
   - Ekstrak rata-rata H, S, V

2. **Training Model**
   - Algoritma: SVM (Support Vector Machine)
   - Fitur: [H_avg, S_avg, V_avg]
   - Output: model.joblib + label_map.joblib

### Prediksi (app.py)

```
Input Gambar
    ↓
Segmentasi HSV (threshold: [0,40,50] - [180,255,255])
    ↓
Validasi Bentuk (circularity, aspect ratio)
    ↓
Validasi Warna (saturation, value)
    ↓
Ekstrak Fitur [H, S, V]
    ↓
Model SVM Prediksi
    ↓
Check Confidence Score
    ↓
Return: "Matang" / "Belum Matang" / "Bukan Buah Apel"
```

## 📊 Threshold & Parameter

| Parameter | Value | Keterangan |
|-----------|-------|------------|
| **HSV Range** | H: 0-180, S: 40-255, V: 50-255 | Segmentasi awal |
| **Circularity** | ≥ 0.25 | Kebulatan objek |
| **Aspect Ratio** | 0.4 - 2.0 | Proporsi lebar/tinggi |
| **Min Area** | 1% gambar | Area minimum objek |
| **Max Area** | 95% gambar | Area maksimum objek |
| **Saturation** | ≥ 20 | Warna tidak pucat |
| **Value** | ≥ 30 | Warna tidak gelap |
| **Confidence** | ≥ 30% | Keyakinan model ML |

## 🎨 Teknologi

- **Backend**: Flask (Python)
- **ML**: scikit-learn (SVM)
- **Computer Vision**: OpenCV
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Real-time**: WebRTC (getUserMedia API)

## 📝 Catatan Penting

1. **base64** adalah library bawaan Python (tidak perlu install)
2. Model harus di-training dulu sebelum menjalankan app.py
3. Dataset minimal 139 gambar (distribusi: Matang + Belum Matang)
4. Browser harus support WebRTC untuk fitur webcam
5. HTTPS diperlukan untuk webcam di production

## 🐛 Troubleshooting

**Error: ModuleNotFoundError: No module named 'flask'**
```powershell
pip install flask opencv-python scikit-learn joblib numpy
```

**Error: Model tidak ditemukan**
```powershell
python train.py  # Train model dulu
```

**Webcam tidak berfungsi**
- Pastikan browser mendapat izin akses kamera
- Gunakan HTTPS (production) atau localhost (development)

## 📈 Peningkatan Future

- [ ] Deep Learning (CNN) untuk akurasi lebih tinggi
- [ ] Deteksi multi-objek dalam satu frame
- [ ] Database logging hasil prediksi
- [ ] Export laporan PDF
- [ ] API REST untuk integrasi eksternal

## 👨‍💻 Developer

Sistem klasifikasi apel dengan validasi multi-layer untuk menghindari false positive.

---

**Status**: ✅ Semua fungsi backend terintegrasi dengan frontend
**Last Update**: November 2025
