"""
Prototipe Web Interaktif Klasifikasi Jenis Sampah (CNN + JST Backpropagation).
Jalankan dengan: streamlit run app.py
"""
import json
import time

from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from config import (
    BEST_MODEL_PATH,
    CLASS_INFO,
    CLASS_NAMES,
    HISTORY_JSON,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    METRICS_JSON,
    OUTPUTS_DIR,
    SPLITS_CSV,
)
from model import load_trained_model

st.set_page_config(
    page_title="Klasifikasi Sampah - CNN JST Backpropagation",
    page_icon="♻️",
    layout="wide",
)


@st.cache_resource
def get_model():
    return load_trained_model(BEST_MODEL_PATH, device="cpu")


def preprocess_image(image: Image.Image) -> torch.Tensor:
    tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return tf(image.convert("RGB")).unsqueeze(0)


def predict_image(model, image: Image.Image):
    tensor = preprocess_image(image)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].numpy()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(probs.argmax())
    return CLASS_NAMES[pred_idx], float(probs[pred_idx]), probs, elapsed_ms


def load_json_if_exists(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    st.title("♻️ Sistem Klasifikasi Jenis Sampah Berbasis Citra Digital")
    st.caption(
        "Prototipe UAS Komputasi Lunak • Metode: CNN (MobileNetV2) + JST Backpropagation (MLP)"
    )

    if not BEST_MODEL_PATH.exists():
        st.error(
            f"Model belum ditemukan di `{BEST_MODEL_PATH}`. "
            "Jalankan `prepare_data.py` lalu `train.py` terlebih dahulu."
        )
        return

    model = get_model()
    tab_demo, tab_eval, tab_info = st.tabs(
        ["🔍 Demo Klasifikasi", "📊 Hasil Evaluasi & Metrik", "ℹ️ Arsitektur & Panduan"]
    )

    # ================= TAB 1: DEMO KLASIFIKASI =================
    with tab_demo:
        st.subheader("Uji Citra Sampah")
        input_mode = st.radio(
            "Pilih sumber gambar:",
            ["Unggah Gambar dari Komputer", "Pilih Sampel dari Test Set"],
            horizontal=True,
        )

        selected_image = None
        true_label_info = None

        if input_mode == "Unggah Gambar dari Komputer":
            uploaded = st.file_uploader(
                "Unggah foto sampah (JPG, JPEG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                selected_image = Image.open(uploaded).convert("RGB")
        else:
            if SPLITS_CSV.exists():
                df_test = pd.read_csv(SPLITS_CSV)
                df_test = df_test[df_test["split"] == "test"].reset_index(drop=True)
                has_local_files = len(df_test) > 0 and Path(df_test.iloc[0]["filepath"]).exists()
                if has_local_files:
                    chosen_class = st.selectbox("Filter kelas sampel:", CLASS_NAMES)
                    subset = df_test[df_test["label"] == chosen_class].reset_index(drop=True)
                    chosen_file = st.selectbox("Pilih file citra:", subset["filename"].tolist())
                    row = subset[subset["filename"] == chosen_file].iloc[0]
                    selected_image = Image.open(row["filepath"]).convert("RGB")
                    true_label_info = row["label"]
                else:
                    st.info(
                        "Dataset lokal tidak disertakan di server cloud ini. "
                        "Silakan gunakan mode **Unggah Gambar dari Komputer** untuk menguji klasifikasi."
                    )
            else:
                st.info(
                    "File `data/splits.csv` belum tersedia di server ini. "
                    "Silakan gunakan mode **Unggah Gambar dari Komputer** untuk menguji klasifikasi."
                )

        if selected_image is not None:
            col_img, col_res = st.columns([1, 1.25])
            with col_img:
                st.image(selected_image, caption="Citra Input", use_container_width=True)

            with col_res:
                pred_cls, conf, probs, elapsed_ms = predict_image(model, selected_image)
                info = CLASS_INFO[pred_cls]

                st.markdown(
                    f"""
                    <div style="border-left: 6px solid {info['warna_hex']}; padding: 14px 18px;
                                background-color: #f8fafc; border-radius: 6px; margin-bottom: 14px;">
                        <div style="font-size: 0.9rem; color: #475569;">Hasil Klasifikasi</div>
                        <div style="font-size: 1.75rem; font-weight: 700; color: {info['warna_hex']};">
                            {info['nama_id']} ({pred_cls})
                        </div>
                        <div style="font-size: 1.0rem; margin-top: 4px;">
                            Tingkat Keyakinan: <b>{conf*100:.2f}%</b> &nbsp;|&nbsp;
                            Waktu Inferensi: <b>{elapsed_ms:.1f} ms</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if true_label_info is not None:
                    if pred_cls == true_label_info:
                        st.success(f"Cocok dengan label aktual: **{true_label_info}**")
                    else:
                        st.error(f"Berbeda dengan label aktual: **{true_label_info}**")

                st.markdown(f"**Kategori:** {info['kategori']}")
                st.markdown(f"**Rekomendasi Tempat Sampah:** {info['tempat_sampah']}")
                st.info(f"**Saran Pemilahan:** {info['saran']}")

                st.markdown(f"##### Distribusi Probabilitas {len(CLASS_NAMES)} Kelas")
                prob_df = pd.DataFrame(
                    {
                        "Kelas": [f"{CLASS_INFO[c]['nama_id']} ({c})" for c in CLASS_NAMES],
                        "Probabilitas (%)": [round(float(p) * 100, 2) for p in probs],
                    }
                ).sort_values("Probabilitas (%)", ascending=True)
                st.bar_chart(prob_df.set_index("Kelas"))
        else:
            st.info("Silakan unggah foto sampah atau pilih sampel dari Test Set untuk memulai klasifikasi.")

    # ================= TAB 2: EVALUASI & METRIK =================
    with tab_eval:
        st.subheader("Performa Model pada Data Uji (Test Set)")
        metrics = load_json_if_exists(METRICS_JSON)
        history = load_json_if_exists(HISTORY_JSON)

        if metrics is not None:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{metrics['accuracy']*100:.2f}%")
            c2.metric("Macro F1-Score", f"{metrics['macro_f1']:.4f}")
            c3.metric("Weighted F1-Score", f"{metrics['weighted_f1']:.4f}")
            c4.metric("Rata-rata Inferensi", f"{metrics['avg_inference_time_ms']:.1f} ms")

            st.markdown("##### Verifikasi Kriteria Keberhasilan")
            crit_rows = []
            for k, v in metrics["success_criteria_check"].items():
                crit_rows.append(
                    {
                        "Kriteria": k,
                        "Target": v["target"],
                        "Hasil Aktual": v["actual"],
                        "Status": "✅ LULUS" if v["passed"] else "❌ BELUM LULUS",
                    }
                )
            st.dataframe(pd.DataFrame(crit_rows), use_container_width=True, hide_index=True)

            st.markdown("##### Metrik per Kelas")
            per_cls_rows = []
            for c in CLASS_NAMES:
                stats = metrics["per_class"][c]
                per_cls_rows.append(
                    {
                        "Kelas": f"{c} ({CLASS_INFO[c]['nama_id']})",
                        "Precision": round(stats["precision"], 4),
                        "Recall": round(stats["recall"], 4),
                        "F1-Score": round(stats["f1-score"], 4),
                        "Support": int(stats["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True, hide_index=True)

        if history is not None:
            st.caption(
                f"Epoch terbaik: **{history['best_epoch']}** • "
                f"Durasi training JST: **{history['training_time_sec']} detik**"
            )

        for title, filename in [
            ("Kurva Pelatihan (Loss, Akurasi, Macro F1)", "training_curves.png"),
            ("Confusion Matrix Test Set", "confusion_matrix.png"),
            ("Contoh Kesalahan Klasifikasi", "misclassified_samples.png"),
            ("Distribusi Dataset (EDA)", "eda_distribusi_kelas.png"),
        ]:
            img_path = OUTPUTS_DIR / filename
            if img_path.exists():
                st.markdown(f"##### {title}")
                st.image(str(img_path), use_container_width=True)

    # ================= TAB 3: ARSITEKTUR & PANDUAN =================
    with tab_info:
        st.subheader("Arsitektur CNN + JST Backpropagation")
        st.markdown(
            f"""
            1. **Input Citra:** Gambar RGB diubah ukurannya menjadi `224 × 224 × 3` dan dinormalisasi (mean/std ImageNet).
            2. **Ekstraksi Fitur Konvolusi (CNN Backbone):** `MobileNetV2` (pretrained ImageNet, dibekukan untuk efisiensi CPU) menghasilkan vektor fitur berdimensi `1280`.
            3. **Klasifikasi JST (Multi-Layer Perceptron):**
               - `Linear(1280 → 512)` → `BatchNorm1d` → `ReLU` → `Dropout(0.4)`
               - `Linear(512 → 128)` → `BatchNorm1d` → `ReLU` → `Dropout(0.3)`
               - `Linear(128 → {len(CLASS_NAMES)})` (logits untuk {len(CLASS_NAMES)} jenis sampah)
            4. **Proses Pembelajaran Backpropagation:**
               - **Forward Propagation:** Menghitung output probabilitas Softmax.
               - **Loss Function:** `CrossEntropyLoss` dengan *class weighting* (mengatasi ketidakseimbangan jumlah data antar kelas) dan *label smoothing*.
               - **Backpropagation:** `loss.backward()` menghitung gradien loss terhadap setiap bobot menggunakan aturan rantai (*chain rule*).
               - **Update Bobot:** Optimizer `Adam` memperbarui bobot JST, dibantu `ReduceLROnPlateau` dan *Early Stopping*.
            """
        )

        st.subheader("Panduan Kategori Pemilahan Sampah")
        guide_rows = []
        for c in CLASS_NAMES:
            info = CLASS_INFO[c]
            guide_rows.append(
                {
                    "Kelas": f"{c} ({info['nama_id']})",
                    "Kategori": info["kategori"],
                    "Tempat Sampah": info["tempat_sampah"],
                    "Saran": info["saran"],
                }
            )
        st.dataframe(pd.DataFrame(guide_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
