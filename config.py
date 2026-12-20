"""
Konfigurasi global sistem klasifikasi jenis sampah berbasis CNN + JST Backpropagation.
Dataset: archive (1) - Garbage Classification (12 kelas, 15.515 citra).
"""
from pathlib import Path

# Path proyek & dataset
BASE_DIR = Path(__file__).resolve().parent
DATASET_NAME = "archive_1_12kelas"
DATASET_DIR = BASE_DIR.parent / "archive (1)" / "garbage_classification"

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
CACHE_DIR = BASE_DIR / "cache"

for _d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Daftar 12 kelas (urutan alfabet sesuai struktur folder archive (1))
CLASS_NAMES = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass",
]
NUM_CLASSES = len(CLASS_NAMES)

# Label Bahasa Indonesia & panduan pemilahan sampah untuk 12 kelas
CLASS_INFO = {
    "battery": {
        "nama_id": "Baterai",
        "kategori": "B3 (Bahan Berbahaya & Beracun)",
        "tempat_sampah": "Tong Merah (Limbah B3)",
        "warna_hex": "#B91C1C",
        "saran": (
            "Jangan dibuang ke tempat sampah biasa atau dibakar karena mengandung logam berat "
            "berbahaya. Kumpulkan dan serahkan ke drop box limbah B3 / e-waste."
        ),
    },
    "biological": {
        "nama_id": "Organik",
        "kategori": "Organik (Mudah Terurai)",
        "tempat_sampah": "Tong Hijau (Sampah Organik)",
        "warna_hex": "#16A34A",
        "saran": (
            "Dapat diolah menjadi kompos, eco-enzyme, atau pakan maggot BSF. "
            "Pisahkan dari plastik pembungkus sebelum dibuang ke tong hijau."
        ),
    },
    "brown-glass": {
        "nama_id": "Kaca Cokelat",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Kuning / Khusus Kaca",
        "warna_hex": "#92400E",
        "saran": (
            "Bilas botol kaca cokelat hingga bersih dan pisahkan tutupnya. "
            "Pisahkan berdasarkan warna kaca untuk memudahkan proses daur ulang."
        ),
    },
    "cardboard": {
        "nama_id": "Kardus",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Biru (Kertas & Kardus)",
        "warna_hex": "#2563EB",
        "saran": (
            "Lipat atau pipihkan kardus terlebih dahulu agar hemat ruang. "
            "Pastikan dalam kondisi kering dan bebas dari sisa makanan/minyak."
        ),
    },
    "clothes": {
        "nama_id": "Pakaian / Tekstil",
        "kategori": "Tekstil - Guna Ulang / Daur Ulang",
        "tempat_sampah": "Drop Box Tekstil / Donasi",
        "warna_hex": "#7C3AED",
        "saran": (
            "Jika masih layak pakai, cuci bersih dan donasikan. "
            "Jika sudah rusak, potong untuk kain lap atau serahkan ke fasilitas daur ulang tekstil."
        ),
    },
    "green-glass": {
        "nama_id": "Kaca Hijau",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Kuning / Khusus Kaca",
        "warna_hex": "#059669",
        "saran": (
            "Bilas wadah/botol kaca hijau dan lepas tutup logam/plastik. "
            "Bungkus pecahan kaca dengan aman agar tidak melukai petugas kebersihan."
        ),
    },
    "metal": {
        "nama_id": "Logam",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Kuning (Logam & Kaleng)",
        "warna_hex": "#D97706",
        "saran": (
            "Kosongkan dan bilas kaleng minuman/makanan. "
            "Pipihkan bila memungkinkan sebelum disetor ke bank sampah."
        ),
    },
    "paper": {
        "nama_id": "Kertas",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Biru (Kertas & Kardus)",
        "warna_hex": "#3B82F6",
        "saran": (
            "Pastikan kertas tidak basah, berminyak, atau terkontaminasi sisa makanan "
            "(kertas berminyak seperti kotak pizza kotor masuk ke residu)."
        ),
    },
    "plastic": {
        "nama_id": "Plastik",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Kuning (Plastik & Kemasan)",
        "warna_hex": "#EAB308",
        "saran": (
            "Kosongkan isi, bilas ringan, dan lepas label jika perlu. "
            "Remukkan botol plastik untuk mengurangi volume."
        ),
    },
    "shoes": {
        "nama_id": "Sepatu / Alas Kaki",
        "kategori": "Tekstil & Karet - Guna Ulang",
        "tempat_sampah": "Drop Box Donasi / Daur Ulang",
        "warna_hex": "#EC4899",
        "saran": (
            "Jika masih layak pakai, bersihkan dan donasikan. "
            "Jika rusak berat, serahkan ke program daur ulang alas kaki atau buang ke residu."
        ),
    },
    "trash": {
        "nama_id": "Residu / Lainnya",
        "kategori": "Residu (Sulit Didaur Ulang)",
        "tempat_sampah": "Tong Abu-abu (Residu)",
        "warna_hex": "#4B5563",
        "saran": (
            "Sampah ini tidak termasuk kategori daur ulang utama. "
            "Masukkan ke tempat sampah residu agar tidak mencemari material daur ulang."
        ),
    },
    "white-glass": {
        "nama_id": "Kaca Bening",
        "kategori": "Anorganik - Daur Ulang",
        "tempat_sampah": "Tong Kuning / Khusus Kaca",
        "warna_hex": "#0891B2",
        "saran": (
            "Bilas botol/toples kaca bening hingga bersih dan pisahkan tutupnya. "
            "Kaca bening bernilai tinggi dalam proses daur ulang."
        ),
    },
}

# Hyperparameter & pengaturan eksperimen
SEED = 42
IMG_SIZE = 224
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

BATCH_SIZE = 64
EPOCHS = 80
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 15
AUG_PASSES = 0  # Dataset archive (1) sudah sangat besar (15.515 citra asli)

# Kriteria keberhasilan proyek (sesuai rumusan masalah UAS)
SUCCESS_CRITERIA = {
    "min_test_accuracy": 0.85,        # >= 85%
    "min_macro_f1": 0.80,             # >= 0.80 (penting karena distribusi kelas tidak seimbang)
    "max_inference_time_ms": 500.0,   # <= 500 ms per gambar di CPU
}

# Normalisasi standar ImageNet untuk MobileNetV2
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Path artifact output
SPLITS_CSV = DATA_DIR / "splits.csv"
BEST_MODEL_PATH = MODELS_DIR / "best_cnn_model.pth"
HISTORY_JSON = OUTPUTS_DIR / "history.json"
METRICS_JSON = OUTPUTS_DIR / "metrics.json"
REPORT_TXT = OUTPUTS_DIR / "classification_report.txt"
