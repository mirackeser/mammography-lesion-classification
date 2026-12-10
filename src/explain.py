"""Açıklanabilirlik (ekstralar 4, 7, 8): Grad-CAM, CBAM uzamsal dikkat haritaları, özellik uzayı (PCA/t-SNE)
ve şekiller için görüntü seçimi.

Grad-CAM (Selvaraju vd., ICCV 2017): hedef katmanın aktivasyonları A_k ve hedef sınıfın ham skoru y_c için
    α_k = ortalama_{i,j} ∂y_c / ∂A_k(i,j)        (kanal ağırlığı)
    harita = ReLU( Σ_k α_k · A_k )               (yalnızca sınıfı destekleyen bölgeler)
Hedef katman üç model için de `model.features` (son evrişim bloğu, 224 girdide 7×7). A, modelin bu katmandan
sonra gerçekten havuzladığı haritadır: DenseNet'te features çıktısının ReLU'su, EfficientNet'te SiLU sonrası
features çıktısı. GAP + doğrusal başlıkta Grad-CAM böylece CAM ile aynı haritayı verir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import f1_score
from torch import nn

from src.models.cbam import CBAM
from src.models.factory import classifier_layer


class GradCAM:
    """Bir modelin bir katmanı için Grad-CAM haritası üretir.

    A = modelin hedef katmandan sonra gerçekten havuzladığı harita. torchvision DenseNet'in forward'ı
    `out = F.relu(self.features(x), inplace=True)` olduğu için DenseNet'te A = ReLU(features çıktısı).
    Bu yerinde (in-place) ReLU yüzünden `register_full_backward_hook` hata verir; ileri kancada saklanan
    tensöre takılan tensör kancası ise ReLU ÖNCESİ değere göre gradyan verir. Bu yüzden:
      1) İleri kanca (yalnızca Grad-CAM hesaplanırken) çıktının bir kopyasını (clone) modele döndürür ve aynı
         tensörü saklar. Modelin sonraki yerinde işlemleri (DenseNet ReLU'su) bu tensöre uygulanır; A forward
         bittikten sonra okunur, yani tam olarak havuzlanan haritadır. EfficientNet'te yerinde işlem yoktur,
         A features çıktısıdır. clone'un geri yayılımı tensör saklamadığından yerinde değişiklik güvenlidir.
      2) Gradyan geri kanca ile değil, `torch.autograd.grad(y_c, A)` ile bu tensörün son haline göre alınır:
         ∂y_c/∂A = havuzlanan haritaya göre gradyan. Parametrelerin `.grad` alanına bir şey yazılmaz.
    `torch.no_grad()` içinde çağrılabilir (içeride `enable_grad` kullanılır). Model eval modunda olmalıdır.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._capturing = False
        self._activation: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if not self._capturing:
            return None                         # Grad-CAM dışında model hiç değişmeden çalışır
        # Model bu kopyayla devam eder; DenseNet'in yerinde ReLU'su da bu tensöre uygulanır.
        self._activation = output.clone()
        return self._activation

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """x: 1×3×H×W. class_idx None ise modelin tahmin ettiği sınıf. Dönüş: H×W, [0, 1] aralığında float32."""
        if x.dim() != 4 or x.shape[0] != 1:
            raise ValueError(f"GradCAM tek görüntü bekler (1×3×H×W), gelen boyut: {tuple(x.shape)}")
        device = next(self.model.parameters()).device
        # Girdi gradyan istesin: parametreler dondurulmuş olsa bile hesap grafiği kurulur.
        # detach() yeni bir tensör döndürdüğü için çağıranın x'i değişmez.
        x = x.detach().to(device).requires_grad_(True)
        self._capturing = True
        try:
            with torch.enable_grad():
                logits = self.model(x)
                activation = self._activation   # forward bitti: sonraki yerinde işlemler uygulanmış hali
                if activation is None:
                    raise RuntimeError("Hedef katman ileri geçişte çalışmadı; target_layer modelin bir parçası mı?")
                c = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                grad = torch.autograd.grad(logits[0, c], activation)[0]
        finally:
            self._capturing = False
            self._activation = None             # grafiği bellekte tutma
        with torch.no_grad():
            weights = grad.mean(dim=(2, 3), keepdim=True)                       # α_k
            cam = F.relu((weights * activation).sum(dim=1, keepdim=True))       # ReLU(Σ α_k A_k)
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            peak = cam.max()
            # Sınıfı destekleyen hiçbir bölge yoksa harita sıfırdır; 0/0 = NaN üretilmez.
            cam = cam / peak if peak > 0 else torch.zeros_like(cam)
        return cam.clamp(0, 1).float().cpu().numpy()

    def remove(self) -> None:
        """İleri kancayı kaldırır; model GradCAM öncesindeki haline döner."""
        self._handle.remove()


def cbam_spatial_maps(model: nn.Module, x: torch.Tensor) -> list[np.ndarray]:
    """DenseNet121 + CBAM'in dört uzamsal dikkat haritası (cbam1–cbam4; 224 girdide 56, 28, 14, 7 piksel).

    Haritalar modülün son forward'ında sakladığı sigmoid değerleridir (normalize edilmez, (0, 1) aralığında);
    her biri bilinear olarak girdi boyutuna (H×W) büyütülür.
    """
    blocks = [getattr(model.features, f"cbam{i}", None) for i in range(1, 5)]
    if not all(isinstance(b, CBAM) for b in blocks):
        raise ValueError("Model features.cbam1..cbam4 modüllerini içermiyor (densenet121_cbam bekleniyor)")
    device = next(model.parameters()).device
    with torch.no_grad():
        model(x.to(device))
        return [F.interpolate(b.last_spatial_map[:1].float(), size=x.shape[-2:], mode="bilinear",
                              align_corners=False)[0, 0].cpu().numpy() for b in blocks]


def extract_features(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Sınıflandırma katmanının (son Linear) girdisi = modelin son katman öncesi özellikleri.

    Dönüş: (N×D float32 özellikler, N int etiket), yükleyici sırasıyla. D: DenseNet 1024, EfficientNet 1280.
    """
    model.to(device).eval()
    feats: list[torch.Tensor] = []
    handle = classifier_layer(model).register_forward_hook(
        lambda module, inputs, output: feats.append(inputs[0].detach().float().cpu()))
    labels = []
    try:
        with torch.no_grad():
            for x, y in loader:
                model(x.to(device))
                labels.append(np.asarray(y))
    finally:
        handle.remove()
    return torch.cat(feats).numpy().astype(np.float32), np.concatenate(labels).astype(int)


def embed_2d(features: np.ndarray, method: str, seed: int = 0) -> np.ndarray:
    """Özellikleri 2 boyuta indirger (müfredat 7. hafta: veri indirgeme). Dönüş: N×2.

    "pca":  doğrudan PCA.
    "tsne": önce PCA ile en fazla 50 boyuta (gürültüyü azaltır, hızlandırır), sonra t-SNE
            (perplexity 30; çok küçük kümelerde örnek sayısının 1 eksiği).
    """
    x = np.asarray(features)
    n, d = x.shape
    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(x)
    if method == "tsne":
        reduced = PCA(n_components=min(50, n, d), random_state=seed).fit_transform(x)
        return TSNE(n_components=2, perplexity=min(30, n - 1), init="pca",
                    random_state=seed).fit_transform(reduced)
    raise ValueError(f"Bilinmeyen yöntem: {method!r}. Seçenekler: 'pca', 'tsne'")


# --- Şekiller için görüntü seçimi (ana tohumun tahmin dosyalarından, deterministik) ---

def align_predictions(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Modellerin tahmin tablolarını case_id ile hizalar.

    Dönüş: case_id'ye göre artan sıralı tablo; sütunlar case_id, y_true ve her model için o modelin
    y_pred'i (sütun adı = model adı). case_id kümeleri ya da gerçek etiketler uyuşmazsa ValueError.
    """
    names = list(preds)
    tables = {m: preds[m].set_index("case_id") for m in names}
    first = tables[names[0]]
    for m, t in tables.items():
        if t.index.has_duplicates:
            raise ValueError(f"{m}: tahmin dosyasında tekrarlanan case_id var")
        if set(t.index) != set(first.index):
            raise ValueError(f"Tahmin dosyalarındaki case_id kümeleri aynı değil ({names[0]} ile {m})")
    order = sorted(first.index)
    out = pd.DataFrame({"case_id": order, "y_true": first.loc[order, "y_true"].to_numpy().astype(int)})
    for m, t in tables.items():
        if not np.array_equal(t.loc[order, "y_true"].to_numpy(), out["y_true"].to_numpy()):
            raise ValueError(f"{m}: gerçek etiketler diğer tahmin dosyalarıyla uyuşmuyor")
        out[m] = t.loc[order, "y_pred"].to_numpy().astype(int)
    return out


def select_cases(aligned: pd.DataFrame, models: list[str], cbam_model: str = "densenet121_cbam",
                 n_per_group: int = 2, num_classes: int = 4) -> pd.DataFrame:
    """Grad-CAM ve CBAM şekillerinin satırları.

    Her sınıf için case_id sırasıyla: üç modelin de doğru bildiği ilk `n_per_group` görüntü
    (group = "all_correct") ve CBAM modelinin yanlış bildiği ilk `n_per_group` görüntü (group = "cbam_wrong").
    Yeterli örnek yoksa daha azı alınır. Dönüş: `aligned` satırları + "group" sütunu, şekil sırasıyla.
    """
    al = aligned.sort_values("case_id", kind="stable")
    all_correct = np.logical_and.reduce([al[m] == al["y_true"] for m in models])
    cbam_wrong = al[cbam_model] != al["y_true"]
    parts = []
    for c in range(num_classes):
        in_class = al["y_true"] == c
        for group, mask in (("all_correct", all_correct), ("cbam_wrong", cbam_wrong)):
            parts.append(al[in_class & mask].head(n_per_group).assign(group=group))
    return pd.concat(parts, ignore_index=True)


def best_model_by_macro_f1(aligned: pd.DataFrame, models: list[str], num_classes: int = 4) -> tuple[str, float]:
    """Macro F1'i en yüksek model ve skoru (eşitlikte `models` sırasındaki ilk model)."""
    scores = {m: float(f1_score(aligned["y_true"], aligned[m], average="macro", labels=list(range(num_classes)),
                                zero_division=0)) for m in models}
    best = max(models, key=lambda m: scores[m])
    return best, scores[best]


def sample_wrong_by_class(aligned: pd.DataFrame, model: str, per_class: int = 4, num_classes: int = 4,
                          seed: int = 0) -> pd.DataFrame:
    """Hata galerisi seçimi: her gerçek sınıftan, modelin yanlış bildiği en çok `per_class` görüntü.

    Her sınıfın yanlışları case_id sırasına dizildikten sonra tohumlu rastgele örneklenir (case_id sırası
    seçimi etkilemez, sonuç tohumla yeniden üretilir). Dönüş: gerçek sınıfa (sonra case_id'ye) göre sıralı satırlar.
    """
    al = aligned.sort_values("case_id", kind="stable")
    wrong = al[al[model] != al["y_true"]]
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(num_classes):
        grp = wrong[wrong["y_true"] == c]
        take = min(per_class, len(grp))
        parts.append(grp.iloc[np.sort(rng.choice(len(grp), size=take, replace=False))])
    return pd.concat(parts).reset_index(drop=True)
