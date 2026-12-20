"""
Persiapan & Eksplorasi Data (EDA) untuk dataset Garbage Classification (archive (1) - 12 kelas).

Langkah:
1. Memindai seluruh gambar pada folder dataset dan memverifikasi integritas file.
2. Melakukan Stratified Split 70% Train / 15% Validation / 15% Test (random_state=42).
3. Menyimpan hasil split ke data/splits.csv.
4. Membuat visualisasi EDA: distribusi kelas dan sampel citra tiap kelas.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split

from config import (
    CLASS_INFO,
    CLASS_NAMES,
    DATA_DIR,
    DATASET_DIR,
    DATASET_NAME,
    OUTPUTS_DIR,
    SEED,
    SPLITS_CSV,
    TEST_RATIO,
    VAL_RATIO,
)


def scan_and_verify_images():
    """Memindai seluruh citra dan memvalidasi bahwa file tidak rusak."""
    records = []
    corrupt_files = []

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {DATASET_DIR}")

    for label_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = DATASET_DIR / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {cls_dir}")

        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
                    mode = im.mode
                records.append(
                    {
                        "filepath": str(img_path),
                        "filename": img_path.name,
                        "label": cls_name,
                        "label_id": label_idx,
                        "width": width,
                        "height": height,
                        "mode": mode,
                    }
                )
            except Exception as e:
                corrupt_files.append({"filepath": str(img_path), "error": str(e)})

    df = pd.DataFrame(records)
    return df, corrupt_files


def create_stratified_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Membagi dataset secara stratified menjadi train (70%), val (15%), test (15%)."""
    temp_ratio = VAL_RATIO + TEST_RATIO
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label_id"],
        random_state=SEED,
    )
    relative_test_ratio = TEST_RATIO / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["label_id"],
        random_state=SEED,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    result = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return result


def plot_class_distribution(df: pd.DataFrame):
    """Membuat grafik batang distribusi kelas per split."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    # Kiri: Total per kelas
    counts = df["label"].value_counts().reindex(CLASS_NAMES)
    colors = [CLASS_INFO[c]["warna_hex"] for c in CLASS_NAMES]
    labels_id = [f"{c}\n({CLASS_INFO[c]['nama_id']})" for c in CLASS_NAMES]

    bars = axes[0].bar(labels_id, counts.values, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_title("Distribusi Total Citra per Kelas (N = {})".format(len(df)), fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Jumlah Citra")
    axes[0].set_ylim(0, counts.max() * 1.18)
    axes[0].tick_params(axis="x", rotation=40, labelsize=8.5)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / len(df)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + counts.max() * 0.015,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )

    # Kanan: Stacked bar per split
    ct = pd.crosstab(df["label"], df["split"]).reindex(CLASS_NAMES)[["train", "val", "test"]]
    ct.plot(
        kind="bar",
        stacked=True,
        ax=axes[1],
        color=["#2563EB", "#F59E0B", "#10B981"],
        edgecolor="black",
        linewidth=0.4,
    )
    axes[1].set_title("Pembagian Dataset Stratified (70% / 15% / 15%)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Jumlah Citra")
    axes[1].set_xlabel("")
    axes[1].set_xticklabels(labels_id, rotation=40, ha="right", fontsize=8.5)
    axes[1].legend(title="Split")

    plt.tight_layout()
    out_path = OUTPUTS_DIR / "eda_distribusi_kelas.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Grafik distribusi kelas disimpan ke: {out_path}")


def plot_sample_images(df: pd.DataFrame, samples_per_class: int = 4):
    """Menampilkan contoh citra dari masing-masing kelas."""
    fig, axes = plt.subplots(
        len(CLASS_NAMES), samples_per_class, figsize=(samples_per_class * 2.5, len(CLASS_NAMES) * 2.3)
    )

    for row, cls_name in enumerate(CLASS_NAMES):
        subset = df[df["label"] == cls_name].sample(
            n=samples_per_class, random_state=SEED
        )
        for col, (_, rec) in enumerate(subset.iterrows()):
            ax = axes[row, col]
            with Image.open(rec["filepath"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.axis("off")
            if col == 0:
                ax.set_title(
                    f"{cls_name.upper()} ({CLASS_INFO[cls_name]['nama_id']})",
                    fontsize=10,
                    fontweight="bold",
                    loc="left",
                    color=CLASS_INFO[cls_name]["warna_hex"],
                )

    plt.suptitle(f"Sampel Citra Dataset Garbage Classification ({len(CLASS_NAMES)} Kelas)", fontsize=14, fontweight="bold", y=1.005)
    plt.tight_layout()
    out_path = OUTPUTS_DIR / "eda_sampel_gambar.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Grid sampel gambar disimpan ke: {out_path}")


def main():
    print("=== MEMULAI PERSIAPAN & EDA DATASET ===")
    print(f"Sumber dataset: {DATASET_DIR}")

    df, corrupt_files = scan_and_verify_images()
    print(f"Total citra valid   : {len(df)}")
    print(f"Total citra rusak   : {len(corrupt_files)}")

    print("\nResolusi unik (top 5):")
    print(df.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).to_string())

    df_splits = create_stratified_splits(df)
    df_splits.to_csv(SPLITS_CSV, index=False)
    print(f"\n[INFO] Stratified split disimpan ke: {SPLITS_CSV}")

    print("\nRingkasan per kelas & split:")
    summary = pd.crosstab(df_splits["label"], df_splits["split"], margins=True).reindex(
        CLASS_NAMES + ["All"]
    )[["train", "val", "test", "All"]]
    print(summary.to_string())

    eda_stats = {
        "dataset_name": DATASET_NAME,
        "dataset_dir": str(DATASET_DIR),
        "num_classes": len(CLASS_NAMES),
        "total_images": int(len(df_splits)),
        "corrupt_images": len(corrupt_files),
        "class_counts": {k: int(v) for k, v in df_splits["label"].value_counts().reindex(CLASS_NAMES).items()},
        "split_counts": {k: int(v) for k, v in df_splits["split"].value_counts().items()},
    }
    with open(DATA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, indent=2)

    plot_class_distribution(df_splits)
    plot_sample_images(df_splits)
    print("\n=== PERSIAPAN DATA SELESAI ===")


if __name__ == "__main__":
    main()
