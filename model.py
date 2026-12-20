"""
Arsitektur Model CNN + JST Backpropagation untuk Klasifikasi Sampah.

Struktur model:
1. Feature Extractor (CNN Backbone): MobileNetV2 (pretrained ImageNet)
   Menghasilkan vektor fitur berdimensi 1280 dari citra RGB 224x224.
2. Classifier Head (JST Multi-Layer Perceptron):
   Linear(1280 -> 512) -> BatchNorm -> ReLU -> Dropout(0.4)
   Linear(512 -> 128)  -> BatchNorm -> ReLU -> Dropout(0.3)
   Linear(128 -> 6)    (logits untuk 6 kelas sampah)

Pelatihan classifier head menggunakan JST Forward Propagation dan Backpropagation
(loss Cross-Entropy dengan class weighting, gradien dihitung melalui chain rule
dengan loss.backward(), bobot diperbarui menggunakan optimizer Adam).
"""
import torch
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


class JSTClassifierHead(nn.Module):
    """Jaringan Syaraf Tiruan (MLP) sebagai classifier head."""

    def __init__(self, in_features: int = 1280, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WasteClassifierCNN(nn.Module):
    """Model end-to-end: CNN Feature Extractor (MobileNetV2) + JST Classifier Head."""

    def __init__(self, num_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.in_features = backbone.classifier[1].in_features  # 1280

        # Bekukan bobot backbone agar pelatihan fokus pada JST classifier head (efisien di CPU)
        for param in self.features.parameters():
            param.requires_grad = False

        self.classifier = JSTClassifierHead(
            in_features=self.in_features, num_classes=num_classes
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Mengekstrak vektor fitur 1280-D dari citra menggunakan layer konvolusi."""
        with torch.no_grad():
            feat = self.features(x)
            feat = self.pool(feat)
            feat = self.flatten(feat)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward propagation penuh dari citra input hingga logits kelas."""
        feat = self.features(x)
        feat = self.pool(feat)
        feat = self.flatten(feat)
        return self.classifier(feat)


def load_trained_model(checkpoint_path, device: str = "cpu") -> WasteClassifierCNN:
    """Memuat model end-to-end terbaik dari file checkpoint .pth."""
    model = WasteClassifierCNN(num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model
