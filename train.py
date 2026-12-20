"""
Pelatihan Model CNN + JST Backpropagation untuk Klasifikasi Jenis Sampah.

Alur pelatihan:
1. Ekstraksi fitur konvolusi menggunakan backbone MobileNetV2 (pretrained ImageNet)
   dengan augmentasi data pada himpunan training (horizontal/vertical flip, rotasi,
   color jitter) agar model tahan terhadap variasi sudut dan pencahayaan.
2. Pelatihan JST Classifier Head (MLP 1280 -> 512 -> 128 -> 6) menggunakan:
   - Forward Propagation : menghitung aktivasi tiap lapisan hingga logits keluaran
   - Perhitungan Loss    : Cross-Entropy Loss dengan class weighting (mengatasi imbalance kelas 'trash')
   - Backpropagation     : loss.backward() menghitung gradien error terhadap seluruh bobot (chain rule)
   - Pembaruan Bobot     : optimizer Adam (optimizer.step()) + ReduceLROnPlateau + Early Stopping
3. Penyimpanan model end-to-end terbaik (MobileNetV2 + JST Head) ke models/best_cnn_model.pth.
"""
import copy
import json
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

from config import (
    AUG_PASSES,
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CACHE_DIR,
    CLASS_NAMES,
    DATASET_NAME,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    HISTORY_JSON,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    LEARNING_RATE,
    NUM_CLASSES,
    OUTPUTS_DIR,
    SEED,
    SPLITS_CSV,
    WEIGHT_DECAY,
)
from model import WasteClassifierCNN


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_transforms():
    """Transformasi prapemrosesan (evaluasi) dan augmentasi (pelatihan)."""
    eval_transform = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    train_aug_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.80, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return eval_transform, train_aug_transform


class WasteImageDataset(Dataset):
    """Dataset citra sampah berbasis DataFrame splits.csv."""

    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with Image.open(row["filepath"]) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, int(row["label_id"])


def extract_split_features(model, df: pd.DataFrame, transform, device: str, desc: str):
    """Mengekstrak fitur CNN dari seluruh citra dalam satu DataFrame."""
    ds = WasteImageDataset(df, transform=transform)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    feats_list, labels_list = [], []
    total = len(ds)
    done = 0
    t0 = time.time()

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            feats = model.extract_features(images)
            feats_list.append(feats.cpu())
            labels_list.append(labels)
            done += len(labels)
            if done == total or done % 640 == 0:
                print(f"  [{desc}] {done}/{total} citra ({time.time() - t0:.1f}s)")

    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def get_or_extract_features(model, df_splits: pd.DataFrame, device: str):
    """Memuat fitur dari cache jika tersedia, atau mengekstrak ulang dengan MobileNetV2."""
    cache_file = CACHE_DIR / f"mobilenetv2_{DATASET_NAME}_aug{AUG_PASSES}_seed{SEED}.pt"
    if cache_file.exists():
        print(f"[INFO] Memuat cache fitur CNN dari: {cache_file}")
        data = torch.load(cache_file, weights_only=False)
        return (
            data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            data["X_test"], data["y_test"],
        )

    eval_tf, train_aug_tf = get_transforms()
    train_df = df_splits[df_splits["split"] == "train"].reset_index(drop=True)
    val_df = df_splits[df_splits["split"] == "val"].reset_index(drop=True)
    test_df = df_splits[df_splits["split"] == "test"].reset_index(drop=True)

    print("[INFO] Mengekstrak fitur CNN (MobileNetV2)...")
    t_start = time.time()

    # Train: citra asli + AUG_PASSES variasi augmentasi
    x_train_parts, y_train_parts = [], []
    xf, yf = extract_split_features(model, train_df, eval_tf, device, "train-orig")
    x_train_parts.append(xf)
    y_train_parts.append(yf)

    for p in range(1, AUG_PASSES + 1):
        xf, yf = extract_split_features(model, train_df, train_aug_tf, device, f"train-aug{p}")
        x_train_parts.append(xf)
        y_train_parts.append(yf)

    X_train = torch.cat(x_train_parts, dim=0)
    y_train = torch.cat(y_train_parts, dim=0)

    X_val, y_val = extract_split_features(model, val_df, eval_tf, device, "val")
    X_test, y_test = extract_split_features(model, test_df, eval_tf, device, "test")

    torch.save(
        {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
        },
        cache_file,
    )
    print(f"[INFO] Ekstraksi & caching selesai dalam {time.time() - t_start:.1f}s -> {cache_file}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def plot_training_curves(history: dict, best_epoch: int):
    """Menyimpan grafik Loss, Accuracy, dan Macro F1 per epoch."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2, color="#2563EB")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2, color="#DC2626")
    axes[0].axvline(best_epoch, linestyle="--", color="gray", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Kurva Loss (Cross-Entropy)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [v * 100 for v in history["train_acc"]], label="Train Acc", linewidth=2, color="#2563EB")
    axes[1].plot(epochs, [v * 100 for v in history["val_acc"]], label="Val Acc", linewidth=2, color="#10B981")
    axes[1].axvline(best_epoch, linestyle="--", color="gray", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Kurva Akurasi (%)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Akurasi (%)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Macro F1
    axes[2].plot(epochs, history["val_macro_f1"], label="Val Macro F1", linewidth=2, color="#D97706")
    axes[2].axvline(best_epoch, linestyle="--", color="gray", alpha=0.8, label=f"Best Epoch ({best_epoch})")
    axes[2].set_title("Kurva Validasi Macro F1-Score", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Riwayat Pelatihan JST Backpropagation (CNN MobileNetV2 + MLP)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = OUTPUTS_DIR / "training_curves.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Grafik kurva pelatihan disimpan ke: {out_path}")


def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=== MEMULAI PELATIHAN MODEL CNN + JST BACKPROPAGATION ===")
    print(f"Perangkat komputasi: {device}")

    if not SPLITS_CSV.exists():
        raise FileNotFoundError(
            f"{SPLITS_CSV} belum ada. Jalankan prepare_data.py terlebih dahulu."
        )

    df_splits = pd.read_csv(SPLITS_CSV)
    model = WasteClassifierCNN(num_classes=NUM_CLASSES, pretrained=True).to(device)

    X_train, y_train, X_val, y_val, _, _ = get_or_extract_features(model, df_splits, device)
    print(f"\nDimensi fitur Train: {tuple(X_train.shape)} | Val: {tuple(X_val.shape)}")

    # Class weighting untuk menangani ketidakseimbangan jumlah data (kelas 'trash' minoritas)
    classes_arr = np.arange(NUM_CLASSES)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes_arr,
        y=y_train.numpy(),
    )
    class_weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    print("Bobot kelas (balanced):")
    for cls_name, w in zip(CLASS_NAMES, weights):
        print(f"  - {cls_name:<10}: {w:.3f}")

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.05)
    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_state_dict = None
    no_improve_count = 0

    print("\n--- Memulai Iterasi Forward & Backpropagation ---")
    t_train_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        # === FASE TRAINING ===
        model.classifier.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()                     # 1. Reset gradien sebelumnya
            logits = model.classifier(batch_x)        # 2. Forward Propagation
            loss = criterion(logits, batch_y)         # 3. Hitung Cross-Entropy Loss
            loss.backward()                           # 4. Backpropagation (hitung gradien)
            optimizer.step()                          # 5. Update bobot JST

            running_loss += loss.item() * batch_y.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # === FASE VALIDASI ===
        model.classifier.eval()
        val_running_loss = 0.0
        val_preds_all, val_targets_all = [], []

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model.classifier(batch_x)
                loss = criterion(logits, batch_y)
                val_running_loss += loss.item() * batch_y.size(0)
                val_preds_all.extend(logits.argmax(dim=1).cpu().numpy())
                val_targets_all.extend(batch_y.cpu().numpy())

        val_loss = val_running_loss / len(val_targets_all)
        val_acc = float(np.mean(np.array(val_preds_all) == np.array(val_targets_all)))
        val_f1 = float(f1_score(val_targets_all, val_preds_all, average="macro"))
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_loss)

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_f1, 5))
        history["lr"].append(current_lr)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            no_improve_count = 0
            marker = "  <-- BEST"
        else:
            no_improve_count += 1

        if epoch == 1 or epoch % 5 == 0 or marker:
            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:5.2f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:5.2f}% F1: {val_f1:.4f} | "
                f"LR: {current_lr:.1e}{marker}"
            )

        if no_improve_count >= EARLY_STOPPING_PATIENCE:
            print(f"\n[INFO] Early stopping dipicu pada epoch {epoch} (tidak membaik selama {EARLY_STOPPING_PATIENCE} epoch).")
            break

    train_duration = time.time() - t_train_start

    # Simpan model end-to-end terbaik
    torch.save(
        {
            "model_state_dict": best_state_dict,
            "dataset_name": DATASET_NAME,
            "class_names": CLASS_NAMES,
            "num_classes": NUM_CLASSES,
            "img_size": IMG_SIZE,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "best_val_macro_f1": best_val_f1,
            "architecture": f"MobileNetV2 (frozen backbone) + JST MLP (1280-512-128-{NUM_CLASSES})",
            "training_time_sec": round(train_duration, 2),
        },
        BEST_MODEL_PATH,
    )

    history_payload = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "best_val_acc": round(best_val_acc, 5),
        "best_val_macro_f1": round(best_val_f1, 5),
        "training_time_sec": round(train_duration, 2),
        "history": history,
    }
    with open(HISTORY_JSON, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    plot_training_curves(history, best_epoch)

    print("\n=== PELATIHAN SELESAI ===")
    print(f"Durasi training JST : {train_duration:.2f} detik")
    print(f"Epoch terbaik       : {best_epoch}")
    print(f"Val Loss terbaik    : {best_val_loss:.4f}")
    print(f"Val Akurasi terbaik : {best_val_acc*100:.2f}%")
    print(f"Val Macro F1 terbaik: {best_val_f1:.4f}")
    print(f"Model disimpan ke   : {BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
