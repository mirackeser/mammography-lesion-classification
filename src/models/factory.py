"""Üç modelin tek bir yerden kurulması (PDF §5).

Üç model de aynı fonksiyonla kurulur ve aynı eğitim kodunu kullanır; böylece modeller
arasındaki fark yalnızca mimariden gelir (kontrollü karşılaştırma).
Modeller ham skor (logit) döndürür; softmax `predict_proba` ile uygulanır.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn
from torchvision import models

from src.models.cbam import CBAM

MODEL_NAMES = ("densenet121", "efficientnet_b0", "densenet121_cbam")
DISPLAY_NAMES = {"densenet121": "DenseNet121", "efficientnet_b0": "EfficientNetB0",
                 "densenet121_cbam": "DenseNet121 + CBAM"}


def _densenet121(num_classes: int, pretrained: bool, head_dropout: float | None = None) -> models.DenseNet:
    m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    linear = nn.Linear(m.classifier.in_features, num_classes)            # 1000 sınıf → 4 sınıf
    # head_dropout yoksa v1 düzeni (classifier = Linear) korunur; v1 checkpoint anahtarları buna bağlıdır.
    m.classifier = linear if head_dropout is None else nn.Sequential(nn.Dropout(head_dropout), linear)
    return m


def add_cbam(model: models.DenseNet, reduction: int = 16, kernel_size: int = 7) -> models.DenseNet:
    """DenseNet121'in her dense bloğundan hemen sonra bir CBAM ekler; mevcut ağırlıklar korunur."""
    layers = OrderedDict()
    for name, module in model.features.named_children():
        layers[name] = module
        if name.startswith("denseblock"):
            layers[f"cbam{name[-1]}"] = CBAM(_out_channels(module), reduction, kernel_size)
    model.features = nn.Sequential(layers)
    return model


def _out_channels(block: nn.Module) -> int:
    """Dense bloğun çıkış kanal sayısı = giriş kanalı + katman sayısı × büyüme oranı."""
    first = next(iter(block.children()))
    in_ch = first.norm1.num_features
    growth = first.conv2.out_channels
    return in_ch + growth * len(list(block.children()))


def build_model(name: str, num_classes: int = 4, pretrained: bool = True,
                cbam_reduction: int = 16, cbam_kernel: int = 7, head_dropout: float | None = None) -> nn.Module:
    """head_dropout=None mimarinin varsayılan başlığıdır (v1). Bir p verilirse üç modelde de sınıflandırıcıdan
    hemen önce tek bir Dropout(p) bulunur (eşit koşullar)."""
    if name == "densenet121":
        return _densenet121(num_classes, pretrained, head_dropout)
    if name == "densenet121_cbam":
        return add_cbam(_densenet121(num_classes, pretrained, head_dropout), cbam_reduction, cbam_kernel)
    if name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)   # Dropout(0.2) korunur
        if head_dropout is not None:
            m.classifier[0] = nn.Dropout(head_dropout)                          # 0.2 → p (parametresiz)
        return m
    raise ValueError(f"Bilinmeyen model: {name!r}. Seçenekler: {MODEL_NAMES}")


def build_model_from_cfg(name: str, cfg: dict, pretrained: bool) -> nn.Module:
    """Modeli bir çalışmanın config'iyle kurar; betiklerin model kurmasının tek yolu budur.

    `train.head_dropout` yoksa (v1 config'i) mimari varsayılanı kullanılır, böylece v1 checkpoint'leri yüklenir.
    """
    return build_model(name, cfg["data"]["num_classes"], pretrained=pretrained,
                       cbam_reduction=cfg["cbam"]["reduction"], cbam_kernel=cfg["cbam"]["kernel_size"],
                       head_dropout=cfg["train"].get("head_dropout"))


def classifier_layer(model: nn.Module) -> nn.Linear:
    """Modelin son doğrusal (sınıflandırma) katmanı."""
    head = model.classifier
    return head if isinstance(head, nn.Linear) else [m for m in head if isinstance(m, nn.Linear)][-1]


def predict_proba(logits: torch.Tensor) -> torch.Tensor:
    """Ham skorları softmax ile sınıf olasılıklarına çevirir (PDF §6: Softmax)."""
    return torch.softmax(logits, dim=1)
