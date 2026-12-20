"""
Evaluasi Komprehensif Model CNN + JST Backpropagation pada Test Set (Unseen Data).

Output yang dihasilkan:
1. outputs/metrics.json             : metrik lengkap & hasil verifikasi kriteria keberhasilan
2. outputs/classification_report.txt: laporan precision, recall, F1-score tiap kelas
3. outputs/confusion_matrix.png     : confusion matrix (jumlah & persentase)
4. outputs/misclassified_samples.png: grid contoh kesalahan klasifikasi untuk analisis
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torchvision import transforms

from config import (
    BEST_MODEL_PATH,
    CLASS_INFO,
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    METRICS_JSON,
    OUTPUTS_DIR,
    REPORT_TXT,
    SPLITS_CSV,
    SUCCESS_CRITERIA,
)
from model import load_trained_model


def get_eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def plot_confusion_matrix(cm: np.ndarray):
    """Menyimpan confusion matrix versi jumlah absolut & normalisasi baris (%)."""
    fig, axes = plt.subplots(1, 2, figsize=(19, 8.2))
    labels = [f"{c}\n({CLASS_INFO[c]['nama_id']})" for c in CLASS_NAMES]

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        ax=axes[0], cbar=True, square=True,
        annot_kws={"size": 8},
    )
    axes[0].set_title("Confusion Matrix (Jumlah Citra)", fontweight="bold")
    axes[0].set_xlabel("Prediksi Model")
    axes[0].set_ylabel("Kelas Aktual")
    axes[0].tick_params(axis="x", rotation=45, labelsize=8)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8)

    cm_pct = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    sns.heatmap(
        cm_pct, annot=True, fmt=".1f", cmap="YlGnBu",
        xticklabels=labels, yticklabels=labels,
        ax=axes[1], cbar=True, square=True, vmin=0, vmax=100,
        annot_kws={"size": 7.5},
    )
    axes[1].set_title("Confusion Matrix (Persentase per Kelas %)", fontweight="bold")
    axes[1].set_xlabel("Prediksi Model")
    axes[1].set_ylabel("Kelas Aktual")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].tick_params(axis="y", rotation=0, labelsize=8)

    plt.suptitle("Evaluasi Model CNN + JST pada Test Set", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = OUTPUTS_DIR / "confusion_matrix.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confusion matrix disimpan ke: {out_path}")


def plot_misclassified(errors: list, max_show: int = 12):
    """Menampilkan contoh citra yang salah diprediksi oleh model."""
    if not errors:
        print("[INFO] Tidak ada kesalahan prediksi pada test set.")
        return

    show_list = errors[:max_show]
    cols = 4
    rows = int(np.ceil(len(show_list) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.2))
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")

    for i, err in enumerate(show_list):
        ax = axes[i]
        with Image.open(err["filepath"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(
            f"Asli: {err['true_label']}\nPred: {err['pred_label']} ({err['confidence']*100:.1f}%)",
            fontsize=9,
            color="#B91C1C",
            fontweight="bold",
        )
        ax.axis("off")

    plt.suptitle(
        f"Contoh Kesalahan Klasifikasi pada Test Set (menampilkan {len(show_list)} dari {len(errors)})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = OUTPUTS_DIR / "misclassified_samples.png"
    plt.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Visualisasi kesalahan disimpan ke: {out_path}")


def main():
    print("=== MEMULAI EVALUASI MODEL PADA TEST SET ===")
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model belum ditemukan: {BEST_MODEL_PATH}. Jalankan train.py terlebih dahulu.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trained_model(BEST_MODEL_PATH, device=device)
    tf = get_eval_transform()

    df_splits = pd.read_csv(SPLITS_CSV)
    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True)
    print(f"Jumlah citra test set (unseen): {len(test_df)}")

    y_true, y_pred, confidences = [], [], []
    inference_times_ms = []
    misclassified = []

    with torch.no_grad():
        for _, row in test_df.iterrows():
            with Image.open(row["filepath"]) as im:
                tensor = tf(im.convert("RGB")).unsqueeze(0).to(device)

            t0 = time.perf_counter()
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(probs.argmax().item())
            conf = float(probs[pred_idx].item())
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            true_idx = int(row["label_id"])
            y_true.append(true_idx)
            y_pred.append(pred_idx)
            confidences.append(conf)
            inference_times_ms.append(elapsed_ms)

            if pred_idx != true_idx:
                misclassified.append(
                    {
                        "filepath": row["filepath"],
                        "filename": row["filename"],
                        "true_label": CLASS_NAMES[true_idx],
                        "pred_label": CLASS_NAMES[pred_idx],
                        "confidence": conf,
                    }
                )

    acc = float(accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, average="macro"))
    macro_r = float(recall_score(y_true, y_pred, average="macro"))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    avg_inf_ms = float(np.mean(inference_times_ms))
    cm = confusion_matrix(y_true, y_pred)

    report_str = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4
    )
    with open(REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("LAPORAN KLASIFIKASI - TEST SET\n")
        f.write("=" * 55 + "\n")
        f.write(report_str)
        f.write("\n" + "=" * 55 + "\n")
        f.write(f"Test Accuracy       : {acc*100:.2f}%\n")
        f.write(f"Macro F1-Score      : {macro_f1:.4f}\n")
        f.write(f"Weighted F1-Score   : {weighted_f1:.4f}\n")
        f.write(f"Total Kesalahan     : {len(misclassified)} / {len(test_df)}\n")
        f.write(f"Rata-rata Inferensi : {avg_inf_ms:.2f} ms / citra (CPU)\n")

    # Pengecekan kriteria keberhasilan
    checks = {
        "test_accuracy": {
            "target": f">= {SUCCESS_CRITERIA['min_test_accuracy']*100:.1f}%",
            "actual": f"{acc*100:.2f}%",
            "passed": bool(acc >= SUCCESS_CRITERIA["min_test_accuracy"]),
        },
        "macro_f1": {
            "target": f">= {SUCCESS_CRITERIA['min_macro_f1']:.2f}",
            "actual": f"{macro_f1:.4f}",
            "passed": bool(macro_f1 >= SUCCESS_CRITERIA["min_macro_f1"]),
        },
        "avg_inference_time_ms": {
            "target": f"<= {SUCCESS_CRITERIA['max_inference_time_ms']:.0f} ms",
            "actual": f"{avg_inf_ms:.2f} ms",
            "passed": bool(avg_inf_ms <= SUCCESS_CRITERIA["max_inference_time_ms"]),
        },
    }

    report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True
    )
    metrics_payload = {
        "num_test_images": int(len(test_df)),
        "num_misclassified": int(len(misclassified)),
        "accuracy": round(acc, 5),
        "macro_precision": round(macro_p, 5),
        "macro_recall": round(macro_r, 5),
        "macro_f1": round(macro_f1, 5),
        "weighted_f1": round(weighted_f1, 5),
        "avg_inference_time_ms": round(avg_inf_ms, 2),
        "per_class": report_dict,
        "success_criteria_check": checks,
        "confusion_matrix": cm.tolist(),
    }
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    plot_confusion_matrix(cm)
    plot_misclassified(misclassified)

    print("\n" + report_str)
    print("=== RINGKASAN EVALUASI & KRITERIA KEBERHASILAN ===")
    print(f"Test Accuracy       : {acc*100:.2f}% (target {checks['test_accuracy']['target']}) -> {'LULUS' if checks['test_accuracy']['passed'] else 'BELUM LULUS'}")
    print(f"Macro F1-Score      : {macro_f1:.4f} (target {checks['macro_f1']['target']}) -> {'LULUS' if checks['macro_f1']['passed'] else 'BELUM LULUS'}")
    print(f"Rata-rata Inferensi : {avg_inf_ms:.2f} ms (target {checks['avg_inference_time_ms']['target']}) -> {'LULUS' if checks['avg_inference_time_ms']['passed'] else 'BELUM LULUS'}")
    print(f"Salah klasifikasi   : {len(misclassified)} dari {len(test_df)} citra")


if __name__ == "__main__":
    main()
