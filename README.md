# Sistem Klasifikasi Jenis Sampah Berbasis Citra Digital (CNN + JST Backpropagation)

Proyek **UAS Komputasi Lunak** — Program Studi Teknik Informatika, Universitas Muhammadiyah Purwokerto.

Sistem ini mengklasifikasikan citra sampah ke dalam **12 kelas** (`battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass`) menggunakan **Convolutional Neural Network (MobileNetV2)** sebagai ekstraktor fitur dan **Jaringan Syaraf Tiruan (Multi-Layer Perceptron) dengan metode Forward & Backpropagation** sebagai pengklasifikasi, dilengkapi rekomendasi pemilahan sampah dan prototipe web interaktif berbasis **Streamlit**.

## 1. Dataset

Sumber: `D:\UAS\archive (1)\garbage_classification` (Total **15.515 citra** dalam **12 kelas**):
- `clothes` (5.325), `shoes` (1.977), `paper` (1.050), `biological` (985), `battery` (945), `cardboard` (891), `plastic` (865), `white-glass` (775), `metal` (769), `trash` (697), `green-glass` (629), `brown-glass` (607).

Pembagian dataset dilakukan secara **stratified** (`random_state=42`):
- **Training:** 70%
- **Validation:** 15%
- **Test (unseen):** 15%

## 2. Cara Menjalankan (Windows PowerShell)

```powershell
cd D:\UAS\sistem_klasifikasi_sampah
.\.venv\Scripts\Activate.ps1

python prepare_data.py   # 1. Verifikasi data, EDA & stratified split
python train.py          # 2. Ekstraksi fitur CNN & training JST Backpropagation
python evaluate.py       # 3. Evaluasi lengkap pada test set
streamlit run app.py     # 4. Jalankan prototipe web di http://localhost:8501
```

## 3. Kriteria Keberhasilan
- **Test Accuracy:** ≥ 85%
- **Macro F1-Score:** ≥ 0.80
- **Waktu Inferensi Rata-rata (CPU):** ≤ 500 ms per citra
