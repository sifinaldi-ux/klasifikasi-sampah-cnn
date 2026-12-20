# LAPORAN PROYEK UJIAN AKHIR SEMESTER (UAS)
# MATA KULIAH KOMPUTASI LUNAK

## Implementasi Convolutional Neural Network (CNN) untuk Klasifikasi Jenis Sampah Berdasarkan Citra Digital sebagai Pendukung Pemilah Sampah

---

### Halaman Sampul

* **Judul Proyek:** Implementasi Convolutional Neural Network (CNN) untuk Klasifikasi Jenis Sampah Berdasarkan Citra Digital sebagai Pendukung Pemilah Sampah Menggunakan Metode JST Backpropagation
* **Mata Kuliah:** Komputasi Lunak
* **Program Studi / Semester / Kelas:** Teknik Informatika / V / [ABCD]
* **Dosen Pengampu:** Dr. Hindayati Mustafidah, S.Si., M.Kom.
* **Institusi:** Fakultas Teknik dan Sains, Universitas Muhammadiyah Purwokerto
* **Tahun Akademik:** Gasal 2026/2027
* **Anggota Kelompok:**
  1. [Nama Anggota 1] — [NIM]
  2. [Nama Anggota 2] — [NIM]
  3. [Nama Anggota 3] — [NIM]
  4. [Nama Anggota 4] — [NIM]
  5. [Nama Anggota 5 (opsional)] — [NIM]

---

### Ringkasan Proyek

Pengelolaan dan pemilahan sampah yang tidak tepat masih menjadi permasalahan lingkungan utama, baik di rumah tangga, kampus, maupun fasilitas publik. Pemilahan manual membutuhkan ketelitian dan sering terkendala kurangnya pemahaman masyarakat terhadap kategori sampah (organik, anorganik daur ulang, tekstil, limbah B3, dan residu). Proyek ini mengembangkan sistem klasifikasi jenis sampah otomatis berbasis citra digital dengan memanfaatkan **Convolutional Neural Network (CNN)** berarsitektur **MobileNetV2** sebagai ekstraktor fitur dan **Jaringan Syaraf Tiruan (JST) Multi-Layer Perceptron** dengan algoritma **Forward Propagation dan Backpropagation** sebagai pengklasifikasi.

Dataset yang digunakan adalah **Garbage Classification (`archive (1)`)** yang terdiri atas **15.515 citra valid** (0 citra rusak) dalam **12 kelas sampah**: `battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, dan `white-glass`. Pembagian data dilakukan secara *stratified* dengan rasio **70% pelatihan (10.860 citra)**, **15% validasi (2.327 citra)**, dan **15% pengujian (2.328 citra)**. Hasil pengujian pada *test set* (*unseen data*) mencapai **akurasi 96,52%** (2.247/2.328 benar), **Macro F1-Score 0,9546**, **Weighted F1-Score 0,9653**, serta **rata-rata waktu inferensi 23,35 ms/citra** pada perangkat CPU. Seluruh kriteria keberhasilan proyek telah terpenuhi dan prototipe web interaktif berbasis **Streamlit** telah siap digunakan untuk mendukung proses pemilahan sampah.

---

### Daftar Isi

* Halaman Sampul
* Ringkasan Proyek
* Daftar Isi
* **A.** Judul dan Identitas Anggota Kelompok
* **B.** Permasalahan yang Diselesaikan
* **C.** Dasar Teori Metode yang Digunakan
* **D.** Data yang Digunakan dan Sumbernya
* **E.** Rancangan dan Implementasi Metode
* **F.** Prosedur, Hasil Pengujian, dan Analisis Hasil
* **G.** Kesimpulan
* **H.** Kontribusi Setiap Anggota
* Daftar Pustaka
* **I.** Lampiran

---

## A. Judul dan Identitas Anggota Kelompok

### Judul Proyek
**Implementasi Convolutional Neural Network (CNN) untuk Klasifikasi Jenis Sampah Berdasarkan Citra Digital sebagai Pendukung Pemilah Sampah Menggunakan Metode JST Backpropagation**

### Identitas Anggota Kelompok
| No. | Nama Lengkap | NIM | Kelas | Peran Utama |
| :-: | :--- | :--- | :-: | :--- |
| 1 | [Nama Anggota 1] | [NIM 1] | [V-X] | Ketua & Integrasi Sistem |
| 2 | [Nama Anggota 2] | [NIM 2] | [V-X] | Pengolahan Data & EDA |
| 3 | [Nama Anggota 3] | [NIM 3] | [V-X] | Pemodelan CNN & JST Backpropagation |
| 4 | [Nama Anggota 4] | [NIM 4] | [V-X] | Evaluasi, Analisis & Prototipe Web |
| 5 | [Nama Anggota 5 (opsional)] | [NIM 5] | [V-X] | Penyusunan Laporan & Slide Presentasi |

---

## B. Permasalahan yang Diselesaikan

### 1. Latar Belakang Masalah
Volume sampah perkotaan terus meningkat setiap tahunnya, sementara tingkat daur ulang masih rendah karena sampah dari sumbernya belum terpilah dengan baik. Kesalahan pemilahan—seperti mencampurkan limbah berbahaya (baterai/B3) dengan sampah rumah tangga biasa, atau mencampurkan sampah organik basah dengan kertas/kardus—menurunkan nilai ekonomi material daur ulang serta meningkatkan risiko pencemaran lingkungan.

Di sisi lain, perkembangan kecerdasan buatan khususnya di bidang *computer vision* dan Komputasi Lunak (**Jaringan Syaraf Tiruan / Convolutional Neural Network**) memungkinkan komputer mengenali jenis sampah secara otomatis melalui citra digital dengan kecepatan dan konsistensi tinggi. Sistem pendukung keputusan berbasis citra ini dapat membantu pengguna mengetahui kategori sampah sekaligus rekomendasi tempat sampah yang sesuai.

### 2. Rumusan Masalah
1. Bagaimana merancang dan mengimplementasikan model **CNN (MobileNetV2)** yang dipadukan dengan **JST Backpropagation (Multi-Layer Perceptron)** untuk mengklasifikasikan citra sampah ke dalam 12 kelas?
2. Bagaimana menangani ketidakseimbangan jumlah data antar kelas (misalnya kelas `clothes` yang dominan dibanding `brown-glass` dan `green-glass`) selama proses pelatihan?
3. Seberapa baik kinerja model pada data uji (*unseen data*) ditinjau dari akurasi, *Macro F1-Score*, *confusion matrix*, dan kecepatan inferensi pada CPU?
4. Bagaimana membangun prototipe aplikasi web interaktif yang mudah digunakan untuk mendukung pemilahan sampah?

### 3. Tujuan Proyek
1. Membangun sistem klasifikasi citra digital jenis sampah 12 kelas berbasis CNN (*transfer learning* MobileNetV2) dan JST Backpropagation.
2. Menerapkan pembobotan kelas (*balanced class weighting*) serta *regularization* (*Dropout*, *BatchNorm*, *Weight Decay*, *Early Stopping*) agar performa seimbang di seluruh kelas.
3. Mengevaluasi performa model secara objektif pada *test set* menggunakan metrik standar klasifikasi multikelas.
4. Menyediakan prototipe web interaktif berbasis Streamlit yang menampilkan hasil prediksi, tingkat keyakinan (*confidence score*), distribusi probabilitas, dan panduan pemilahan sampah.

### 4. Kriteria Keberhasilan
| Kriteria Keberhasilan | Target | Alasan Pemilihan |
| :--- | :---: | :--- |
| **Test Accuracy** | ≥ 85,0% | Memastikan ketepatan klasifikasi secara keseluruhan pada citra baru. |
| **Macro F1-Score** | ≥ 0,80 | Memastikan performa merata di semua 12 kelas meskipun jumlah data tidak seimbang. |
| **Waktu Inferensi (CPU)** | ≤ 500 ms/citra | Memastikan prototipe responsif untuk penggunaan nyata dan demo tanpa GPU. |

---

## C. Dasar Teori Metode yang Digunakan

### 1. Jaringan Syaraf Tiruan (JST)
Jaringan Syaraf Tiruan (*Artificial Neural Network* / ANN) adalah model komputasi lunak yang terinspirasi dari struktur dan cara kerja jaringan saraf biologis manusia (Goodfellow dkk., 2016). JST tersusun atas lapisan neuron (*input layer*, *hidden layer*, dan *output layer*) yang saling terhubung melalui bobot (*weight*, $w$) dan bias ($b$). Setiap neuron menghitung kombinasi linear masukan dan meneruskannya ke fungsi aktivasi non-linear seperti **ReLU** (*Rectified Linear Unit*):

$$\text{ReLU}(z) = \max(0, z)$$

### 2. Convolutional Neural Network (CNN)
CNN adalah arsitektur *deep learning* yang dirancang khusus untuk memproses data berstruktur grid seperti citra digital (LeCun dkk., 2015). CNN bekerja dengan mengekstraksi fitur visual secara hierarkis—mulai dari tepi, tekstur, dan warna pada lapisan awal hingga pola objek kompleks pada lapisan akhir—melalui operasi konvolusi (*convolution*), normalisasi, aktivasi non-linear, dan *pooling* (reduksi dimensi spasial).

### 3. Arsitektur MobileNetV2 & Transfer Learning
*Transfer learning* memanfaatkan pengetahuan (bobot konvolusi) yang telah dipelajari model pada dataset besar seperti **ImageNet**, lalu mengadaptasinya untuk tugas klasifikasi baru. **MobileNetV2** (Sandler dkk., 2018) dipilih karena ringan dan efisien untuk perangkat CPU berkat dua komponen utamanya:
* ***Depthwise Separable Convolution***: memangkas jumlah parameter dan beban komputasi dibanding konvolusi standar.
* ***Inverted Residual with Linear Bottleneck***: mempertahankan informasi fitur penting antar lapisan.

Pada sistem ini, *backbone* MobileNetV2 menghasilkan vektor fitur berdimensi **1.280** untuk setiap citra berukuran $224 \times 224 \times 3$.

### 4. Forward Propagation
*Forward propagation* adalah proses penerusan data masukan dari *input layer* ke *hidden layer* hingga *output layer* untuk menghasilkan prediksi. Pada klasifikasi multikelas ($C = 12$), vektor *logits* $z$ diubah menjadi probabilitas tiap kelas menggunakan fungsi aktivasi **Softmax**:

$$P(y = i \mid x) = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

### 5. Fungsi Loss (Weighted Cross-Entropy Loss)
Untuk mengukur seberapa besar kesalahan prediksi model terhadap label aktual, digunakan **Cross-Entropy Loss** dengan pembobotan kelas (*balanced class weights*) guna mengompensasi ketidakseimbangan distribusi kelas serta *label smoothing* ($0{,}05$) untuk mencegah *overconfidence*:

$$\mathcal{L} = -\sum_{i=1}^{C} w_i \, y_i \log(\hat{y}_i)$$

dengan $w_i$ adalah bobot kelas ke-$i$, $y_i$ adalah label target, dan $\hat{y}_i$ adalah probabilitas prediksi Softmax.

### 6. Backpropagation dan Pembaruan Bobot (Optimizer Adam)
*Backpropagation* (Rumelhart dkk., 1986) adalah algoritma pembelajaran terawasi yang menghitung gradien fungsi *loss* terhadap setiap bobot dan bias menggunakan **aturan rantai (*chain rule*)** kalkulus dari lapisan keluaran mundur ke lapisan masukan:

$$\frac{\partial \mathcal{L}}{\partial w^{(l)}} = \frac{\partial \mathcal{L}}{\partial a^{(l)}} \cdot \frac{\partial a^{(l)}}{\partial z^{(l)}} \cdot \frac{\partial z^{(l)}}{\partial w^{(l)}}$$

Gradien yang diperoleh (`loss.backward()`) kemudian digunakan oleh optimizer **Adam** (*Adaptive Moment Estimation*, Kingma & Ba, 2015) untuk memperbarui bobot JST (`optimizer.step()`) secara adaptif dengan dukungan *learning rate scheduler* (`ReduceLROnPlateau`).

### 7. Referensi Teori
Teori metode dalam proyek ini merujuk pada LeCun dkk. (2015), Goodfellow dkk. (2016), Rumelhart dkk. (1986), Sandler dkk. (2018), dan Kingma & Ba (2015) sebagaimana dicantumkan lengkap pada bagian **Daftar Pustaka**.

---

## D. Data yang Digunakan dan Sumbernya

### 1. Sumber Data
Dataset yang digunakan adalah **Garbage Classification (`archive (1)`)** yang bersumber dari repositori publik Kaggle (*Garbage Classification — 12 Classes*, direktori lokal `D:\UAS\archive (1)\garbage_classification`). Seluruh **15.515 citra** telah diverifikasi integritasnya menggunakan skrip `prepare_data.py` dengan hasil **0 citra rusak (*corrupt*)**.

### 2. Distribusi dan Pembagian Data
Pembagian dataset dilakukan secara ***stratified split*** (`random_state=42`) dengan proporsi **70% Training (10.860 citra)**, **15% Validation (2.327 citra)**, dan **15% Test (2.328 citra)** agar distribusi tiap kelas tetap proporsional di ketiga himpunan.

| No. | Kelas (EN) | Nama Indonesia | Kategori Pemilahan | Train (70%) | Val (15%) | Test (15%) | Total | Persentase |
| :-: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `battery` | Baterai | Limbah B3 | 661 | 142 | 142 | 945 | 6,1% |
| 2 | `biological` | Organik | Organik (Mudah Terurai) | 689 | 148 | 148 | 985 | 6,3% |
| 3 | `brown-glass` | Kaca Cokelat | Anorganik - Daur Ulang | 425 | 91 | 91 | 607 | 3,9% |
| 4 | `cardboard` | Kardus | Anorganik - Daur Ulang | 624 | 133 | 134 | 891 | 5,7% |
| 5 | `clothes` | Pakaian / Tekstil | Tekstil - Guna Ulang | 3.727 | 799 | 799 | 5.325 | 34,3% |
| 6 | `green-glass` | Kaca Hijau | Anorganik - Daur Ulang | 440 | 95 | 94 | 629 | 4,1% |
| 7 | `metal` | Logam | Anorganik - Daur Ulang | 538 | 116 | 115 | 769 | 5,0% |
| 8 | `paper` | Kertas | Anorganik - Daur Ulang | 735 | 157 | 158 | 1.050 | 6,8% |
| 9 | `plastic` | Plastik | Anorganik - Daur Ulang | 606 | 129 | 130 | 865 | 5,6% |
| 10 | `shoes` | Sepatu / Alas Kaki | Tekstil & Karet | 1.384 | 296 | 297 | 1.977 | 12,7% |
| 11 | `trash` | Residu / Lainnya | Residu | 488 | 105 | 104 | 697 | 4,5% |
| 12 | `white-glass` | Kaca Bening | Anorganik - Daur Ulang | 543 | 116 | 116 | 775 | 5,0% |
| | **Total** | | | **10.860** | **2.327** | **2.328** | **15.515** | **100,0%** |

Resolusi citra bervariasi (5 resolusi terbanyak: `400×533` sebanyak 2.590 citra, `512×384` sebanyak 2.358 citra, `225×225` sebanyak 2.004 citra, `400×534` sebanyak 1.077 citra, dan `275×183` sebanyak 691 citra), sehingga seluruh citra diseragamkan ke ukuran **`224×224` piksel RGB** pada tahap prapemrosesan.

### 3. Visualisasi Eksplorasi Data (EDA)
* ![Distribusi Kelas Dataset](outputs/eda_distribusi_kelas.png)
* ![Sampel Citra 12 Kelas](outputs/eda_sampel_gambar.png)

---

## E. Rancangan dan Implementasi Metode

### 1. Input dan Output Sistem
* **Input:** Citra digital sampah berformat `.jpg`, `.jpeg`, `.png`, `.bmp`, atau `.webp`.
* **Prapemrosesan:** Konversi ke RGB, *resize* ke `224 × 224` piksel, konversi ke tensor `[0, 1]`, dan normalisasi standar ImageNet (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
* **Output:**
  1. Prediksi kelas sampah (1 dari 12 kelas) beserta tingkat keyakinan (*confidence score* dalam %).
  2. Distribusi probabilitas seluruh 12 kelas.
  3. Rekomendasi pemilahan sampah (kategori, warna tempat sampah, dan saran pengolahan).

### 2. Arsitektur Model (`WasteClassifierCNN`)
1. **CNN Feature Extractor (`MobileNetV2` pretrained ImageNet):** dibekukan (*frozen backbone*) untuk mengekstrak **1.280 fitur visual** secara efisien di CPU.
2. **JST Classifier Head (Multi-Layer Perceptron — dilatih dengan Backpropagation):**
   * `Linear(1280 → 512)` → `BatchNorm1d(512)` → `ReLU` → `Dropout(0.4)`
   * `Linear(512 → 128)` → `BatchNorm1d(128)` → `ReLU` → `Dropout(0.3)`
   * `Linear(128 → 12)` (menghasilkan *logits* untuk 12 kelas sampah)

### 3. Hyperparameter & Pembobotan Kelas
* `batch_size = 64`, `max_epochs = 80`, `learning_rate = 1e-3`, `weight_decay = 1e-4`
* `label_smoothing = 0.05`, `ReduceLROnPlateau(factor=0.5, patience=5)`, `early_stopping_patience = 15`
* **Balanced Class Weights:** karena `clothes` berjumlah 5.325 citra (bobot **0,243**), kelas minoritas diberi bobot lebih besar seperti `brown-glass` (**2,129**), `green-glass` (**2,057**), `trash` (**1,855**), `metal` (**1,682**), dan `white-glass` (**1,667**).

### 4. Diagram Alur Sistem
```mermaid
flowchart TD
    A["Input Dataset archive (1)<br/>15.515 Citra, 12 Kelas"] --> B["Verifikasi Integritas & EDA<br/>(prepare_data.py)"]
    B --> C["Stratified Split (seed=42)<br/>Train 70% | Val 15% | Test 15%"]
    C --> D["Prapemrosesan Citra<br/>RGB, Resize 224x224, Normalisasi ImageNet"]
    D --> E["Ekstraksi Fitur CNN<br/>MobileNetV2 (1.280 Fitur)"]
    E --> F["Pelatihan JST MLP (train.py)<br/>Forward Pass → Weighted Cross-Entropy Loss"]
    F --> G["Backpropagation (loss.backward)<br/>Update Bobot Adam + Early Stopping"]
    G --> H["Simpan Model Terbaik<br/>(models/best_cnn_model.pth)"]
    H --> I["Evaluasi Test Set (evaluate.py)<br/>Akurasi, F1-Score, Confusion Matrix"]
    H --> J["Prototipe Web Streamlit (app.py)<br/>Upload/Pilih Citra → Prediksi & Saran Pemilahan"]
```

### 5. Implementasi Program Python
Sistem diimplementasikan secara modular menggunakan **Python 3.11**, **PyTorch**, **Torchvision**, **scikit-learn**, **Matplotlib/Seaborn**, **Pandas**, **Pillow**, dan **Streamlit**:
* `config.py` — konfigurasi path, 12 kelas, panduan pemilahan, hyperparameter, dan kriteria keberhasilan.
* `model.py` — definisi kelas `JSTClassifierHead` dan `WasteClassifierCNN` serta fungsi pemuatan checkpoint.
* `prepare_data.py` — validasi citra, *stratified split*, dan pembuatan grafik EDA.
* `train.py` — ekstraksi fitur CNN (dengan *caching*), pelatihan JST Forward & Backpropagation, *early stopping*, dan penyimpanan kurva pelatihan.
* `evaluate.py` — pengujian penuh pada 2.328 citra *test set*, pembuatan *confusion matrix*, visualisasi kesalahan prediksi, dan verifikasi kriteria keberhasilan.
* `app.py` — prototipe web interaktif berbasis Streamlit.

---

## F. Prosedur, Hasil Pengujian, dan Analisis Hasil

### 1. Prosedur & Skenario Pengujian
1. **Validasi Dataset:** memastikan seluruh 15.515 citra terbaca tanpa kerusakan.
2. **Pemantauan Pelatihan & Validasi:** melatih JST hingga konvergen menggunakan *early stopping* berbasis *validation loss* terendah.
3. **Pengujian Data Uji (*Unseen Test Set*):** menguji model terbaik pada **2.328 citra** yang tidak pernah digunakan saat pelatihan untuk mengukur *Accuracy*, *Precision*, *Recall*, *Macro F1-Score*, *Weighted F1-Score*, dan *confusion matrix*.
4. **Pengujian Kecepatan Inferensi:** mengukur rata-rata waktu prediksi satu citra pada CPU (Intel Core i3-1115G4, RAM 7,7 GB).
5. **Pengujian Prototipe Web:** menjalankan demo aplikasi Streamlit (`http://localhost:8501`) dengan skenario unggah gambar baru maupun sampel dari *test set*.

### 2. Hasil Pelatihan
* **Durasi ekstraksi fitur CNN (15.515 citra):** 455,6 detik (tersimpan di `cache/`).
* **Durasi pelatihan JST Backpropagation:** 92,76 detik.
* **Epoch terbaik:** **Epoch ke-53** (*early stopping* dipicu pada epoch ke-68).
* **Validation Loss terbaik:** **0,5229** | **Validation Accuracy:** **96,73%** | **Validation Macro F1:** **0,9520**.

![Kurva Pelatihan CNN + JST Backpropagation](outputs/training_curves.png)

### 3. Hasil Pengujian Test Set (2.328 Citra Unseen)

#### a. Verifikasi Kriteria Keberhasilan
| Kriteria | Target | Hasil Aktual | Status |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | ≥ 85,0% | **96,52%** (2.247 / 2.328 benar) | **LULUS** |
| **Macro F1-Score** | ≥ 0,80 | **0,9546** | **LULUS** |
| **Weighted F1-Score** | — | **0,9653** | — |
| **Rata-rata Inferensi (CPU)** | ≤ 500 ms | **23,35 ms / citra** | **LULUS** |
| **Jumlah Salah Klasifikasi** | — | **81 dari 2.328 citra** (3,48%) | — |

#### b. Metrik Evaluasi per Kelas
| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | ---: |
| `battery` (Baterai) | 0,9658 | 0,9930 | 0,9792 | 142 |
| `biological` (Organik) | 0,9932 | 0,9797 | 0,9864 | 148 |
| `brown-glass` (Kaca Cokelat) | 0,9677 | 0,9890 | 0,9783 | 91 |
| `cardboard` (Kardus) | 0,9701 | 0,9701 | 0,9701 | 134 |
| `clothes` (Pakaian / Tekstil) | 0,9962 | 0,9787 | 0,9874 | 799 |
| `green-glass` (Kaca Hijau) | 0,9474 | 0,9574 | 0,9524 | 94 |
| `metal` (Logam) | 0,9633 | 0,9130 | 0,9375 | 115 |
| `paper` (Kertas) | 0,9375 | 0,9494 | 0,9434 | 158 |
| `plastic` (Plastik) | 0,8702 | 0,8769 | 0,8736 | 130 |
| `shoes` (Sepatu / Alas Kaki) | 0,9544 | 0,9865 | 0,9702 | 297 |
| `trash` (Residu / Lainnya) | 0,9709 | 0,9615 | 0,9662 | 104 |
| `white-glass` (Kaca Bening) | 0,8992 | 0,9224 | 0,9106 | 116 |
| **Macro Avg** | **0,9530** | **0,9565** | **0,9546** | **2.328** |
| **Weighted Avg** | **0,9656** | **0,9652** | **0,9653** | **2.328** |

![Confusion Matrix Test Set 12 Kelas](outputs/confusion_matrix.png)
![Contoh Kesalahan Klasifikasi](outputs/misclassified_samples.png)

### 4. Analisis Hasil
1. **Kinerja sangat tinggi dan merata:** Nilai *Test Accuracy* **96,52%** hampir identik dengan *Validation Accuracy* **96,73%**, menunjukkan model memiliki kemampuan generalisasi yang baik. Selisih kecil antara *Macro F1* (**0,9546**) dan *Weighted F1* (**0,9653**) membuktikan strategi *balanced class weighting* berhasil menjaga performa pada kelas minoritas (`brown-glass` F1 = 0,9783; `green-glass` F1 = 0,9524; `trash` F1 = 0,9662).
2. **Analisis kesalahan utama:** Dari total **81 kesalahan** (3,48%), pola kebingungan yang paling sering muncul bersifat wajar secara visual:
   * `clothes` → `shoes` (**13 citra**): sama-sama kategori produk fesyen/tekstil.
   * `plastic` → `white-glass` (**6 citra**) dan `white-glass` → `plastic` (**5 citra**): keduanya sering berbentuk botol transparan dengan pantulan cahaya serupa.
   * `plastic` → `paper` (**5 citra**) dan `metal` → `plastic` (**4 citra**): kemasan tipis atau reflektif dapat menyerupai tekstur kelas lain.
3. **Efisiensi komputasi:** Dengan waktu inferensi rata-rata **23,35 ms/citra** pada CPU standar (~42 citra/detik), sistem sangat layak dioperasikan secara *real-time* sebagai aplikasi pendukung pemilahan sampah tanpa memerlukan GPU khusus.

---

## G. Kesimpulan

1. Sistem klasifikasi jenis sampah 12 kelas berbasis **CNN (MobileNetV2)** dan **JST Backpropagation (MLP)** berhasil dirancang, dilatih, dan diimplementasikan menggunakan dataset `archive (1)` (15.515 citra valid).
2. Seluruh **kriteria keberhasilan** proyek berhasil dilampaui: *Test Accuracy* **96,52%** (target ≥ 85%), *Macro F1-Score* **0,9546** (target ≥ 0,80), dan kecepatan inferensi rata-rata **23,35 ms/citra** di CPU (target ≤ 500 ms).
3. Penerapan *balanced class weighting* dan *regularization* (*BatchNorm*, *Dropout*, *label smoothing*, *Early Stopping*) efektif mengatasi ketidakseimbangan kelas.
4. Prototipe web interaktif berbasis **Streamlit** telah berfungsi dengan baik untuk mengklasifikasikan citra sampah sekaligus memberikan rekomendasi pemilahan (organik, anorganik daur ulang, tekstil, limbah B3, dan residu).
5. **Saran pengembangan:** menambahkan *fine-tuning* pada lapisan akhir MobileNetV2, memperluas variasi foto dari kamera lapangan (*real-world background*), serta membedakan lebih baik material transparan (`plastic` vs `white-glass`).

---

## H. Kontribusi Setiap Anggota

| No. | Nama Anggota | Kontribusi Spesifik | Persentase |
| :-: | :--- | :--- | :-: |
| 1 | [Nama Anggota 1] | Koordinasi proyek, perancangan arsitektur sistem, integrasi akhir & pengujian demo | 20%–25% |
| 2 | [Nama Anggota 2] | Pengumpulan dataset `archive (1)`, verifikasi integritas data, *stratified split*, dan visualisasi EDA (`prepare_data.py`) | 20%–25% |
| 3 | [Nama Anggota 3] | Implementasi model CNN MobileNetV2 & JST Backpropagation, penentuan hyperparameter, dan pelatihan (`model.py`, `train.py`) | 20%–25% |
| 4 | [Nama Anggota 4] | Evaluasi *test set*, pembuatan *confusion matrix*, analisis kesalahan, dan prototipe web Streamlit (`evaluate.py`, `app.py`) | 20%–25% |
| 5 | [Nama Anggota 5 (opsional)] | Penyusunan laporan akhir, daftar pustaka, *slide* presentasi, dan dokumentasi petunjuk penggunaan | 20% |

---

## Daftar Pustaka

* Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
* Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *Proceedings of the 3rd International Conference on Learning Representations (ICLR)*.
* LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep Learning. *Nature*, 521(7553), 436–444.
* Paszke, A., dkk. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32.
* Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323(6088), 533–536.
* Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 4510–4520.
* Mostafa, M. (2020). *Garbage Classification (12 Classes)* [Dataset]. Kaggle.

---

## I. Lampiran

### 1. Tayangan Prototipe Web
> *[Tempelkan screenshot aplikasi Streamlit `http://localhost:8501` di bagian ini: (a) Tab Demo Klasifikasi beserta hasil prediksi & rekomendasi pemilahan, (b) Tab Hasil Evaluasi & Metrik.]*

### 2. Daftar File Source Code Python
Seluruh *source code* tersimpan pada direktori `D:\UAS\sistem_klasifikasi_sampah\`:
* `config.py` — konfigurasi global, 12 kelas, dan kriteria keberhasilan
* `model.py` — arsitektur `WasteClassifierCNN` (MobileNetV2 + JST MLP)
* `prepare_data.py` — verifikasi dataset, EDA, dan *stratified split*
* `train.py` — ekstraksi fitur CNN & pelatihan JST Backpropagation
* `evaluate.py` — evaluasi *test set*, *confusion matrix*, dan analisis error
* `app.py` — prototipe web interaktif berbasis Streamlit
* `requirements.txt` — daftar pustaka Python

### 3. Petunjuk Menjalankan Program (Windows PowerShell)
```powershell
# 1. Masuk ke folder proyek
cd D:\UAS\sistem_klasifikasi_sampah

# 2. Aktifkan virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Jalankan pipeline (opsional jika model & hasil sudah tersedia)
python prepare_data.py   # Verifikasi data, EDA & stratified split
python train.py          # Ekstraksi fitur CNN & pelatihan JST Backpropagation
python evaluate.py       # Evaluasi lengkap pada test set

# 4. Jalankan prototipe web interaktif
streamlit run app.py
```
Setelah perintah terakhir dijalankan, buka alamat **`http://localhost:8501`** pada browser.
