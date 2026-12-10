"""Açıklanabilirlik şekilleri (ekstralar 4, 7, 8): Grad-CAM, CBAM dikkat haritaları, PCA/t-SNE, hata galerisi.

Ana tohumun (cfg["train"]["main_seed"]) checkpoint'leri ve tahmin dosyaları kullanılır; önce
scripts/evaluate_all.py çalıştırılmış olmalıdır. Çıktılar (cfg["paths"]["figures_dir"] altında):
  gradcam_grid.png, cbam_spatial_maps.png (+ sınıf başına gradcam_grid_<sınıf>.png, cbam_spatial_maps_<sınıf>.png),
  embedding_pca.png, embedding_tsne.png, error_gallery.png

Kullanım:
  python scripts/explain.py
  python scripts/explain.py --config config.yaml
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPS'te olmayan işlem olursa CPU'ya düş

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.dataset import CBISDataset  # noqa: E402
from src.explain import (GradCAM, align_predictions, best_model_by_macro_f1, cbam_spatial_maps,  # noqa: E402
                         embed_2d, extract_features, sample_wrong_by_class, select_cases)
from src.data.labels import CLASS_NAMES  # noqa: E402
from src.models.factory import DISPLAY_NAMES, build_model  # noqa: E402
from src.train import get_device  # noqa: E402
from src.viz_explain import (cbam_title, gradcam_title, plot_cbam_maps, plot_embedding,  # noqa: E402
                             plot_error_gallery, plot_gradcam_grid)

CBAM_MODEL = "densenet121_cbam"
GROUP_NOTES = {"all_correct": "üç model doğru", "cbam_wrong": "CBAM yanlış"}
GALLERY_PER_CLASS = 4
GALLERY_SEED = 0
CLASS_SLUGS = ["benign_mass", "malignant_mass", "benign_calcification", "malignant_calcification"]


def load_model(name: str, cfg: dict, ckpt: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(name, cfg["data"]["num_classes"], pretrained=False,
                        cbam_reduction=cfg["cbam"]["reduction"], cbam_kernel=cfg["cbam"]["kernel_size"])
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model.to(device).eval()


def read_gray(image_dir: Path, case_id: str) -> np.ndarray:
    """Önbellekteki 224×224 gri PNG (modelin gördüğü görüntü)."""
    img = cv2.imread(str(image_dir / f"{case_id}.png"), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(image_dir / f"{case_id}.png")
    return img


def check_prediction(model, x: torch.Tensor, expected: int, name: str, case_id: str) -> None:
    """Yüklenen model tahmin dosyasındaki sınıfı vermiyorsa uyarır (eski tahmin dosyası belirtisi)."""
    with torch.no_grad():
        now = int(model(x.to(next(model.parameters()).device)).argmax(dim=1).item())
    if now != expected:
        print(f"UYARI: {name} / {case_id}: tahmin dosyasında sınıf {expected}, yüklenen model {now} veriyor "
              f"(tahmin dosyası eski olabilir; Grad-CAM dosyadaki sınıf için çizildi)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    t0 = time.perf_counter()

    cfg = load_config(a.config)
    paths = cfg["paths"]
    seed, models = cfg["train"]["main_seed"], list(cfg["models"])
    num_classes = cfg["data"]["num_classes"]
    pred_dir, runs_dir = Path(paths["predictions_dir"]), Path(paths["runs_dir"])
    image_dir, figures = Path(paths["processed_dir"]), Path(paths["figures_dir"])
    if CBAM_MODEL not in models:
        sys.exit(f"HATA: config'teki modeller arasında {CBAM_MODEL} yok; CBAM şekilleri üretilemez.")
    needed = [p for m in models for p in (pred_dir / f"{m}_seed{seed}.csv", runs_dir / f"{m}_seed{seed}" / "best.pt")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        sys.exit(f"HATA: şu dosyalar eksik: {', '.join(missing)}. Önce eğitimi ve "
                 f"python scripts/evaluate_all.py'yi tamamlayın.")

    aligned = align_predictions({m: pd.read_csv(pred_dir / f"{m}_seed{seed}.csv") for m in models})
    splits = pd.read_csv(paths["splits"])
    test_df = splits[splits["split"] == "test"].reset_index(drop=True)
    same_ids = set(test_df["case_id"]) == set(aligned["case_id"])
    if not same_ids or not np.array_equal(
            test_df.set_index("case_id").loc[aligned["case_id"], "label"].to_numpy(), aligned["y_true"].to_numpy()):
        sys.exit("HATA: tahmin dosyalarındaki case_id'ler ya da etiketler test kümesiyle uyuşmuyor; "
                 "python scripts/evaluate_all.py'yi yeniden çalıştırın.")
    figures.mkdir(parents=True, exist_ok=True)
    device = get_device()
    nets = {m: load_model(m, cfg, runs_dir / f"{m}_seed{seed}" / "best.pt", device) for m in models}
    print(f"Açıklanabilirlik: tohum {seed}, {len(aligned)} test görüntüsü, cihaz {device}")

    # 1) Grad-CAM ve CBAM: her sınıftan ilk 2 "üç model doğru" ve ilk 2 "CBAM yanlış" görüntü
    sel = select_cases(aligned, models, CBAM_MODEL, num_classes=num_classes)
    ds = CBISDataset(pd.DataFrame({"case_id": sel["case_id"], "label": sel["y_true"]}), image_dir,
                     train=False, aug=cfg["augment"])
    inputs = [ds[i][0].unsqueeze(0) for i in range(len(ds))]
    rows = [{"image": read_gray(image_dir, cid), "case_id": cid, "true": int(y), "note": GROUP_NOTES[g],
             "maps": {}, "preds": {}} for cid, y, g in zip(sel["case_id"], sel["y_true"], sel["group"])]
    for m in models:
        cam = GradCAM(nets[m], nets[m].features)
        for row, x, pred in zip(rows, inputs, sel[m].astype(int).tolist()):
            check_prediction(nets[m], x, pred, m, row["case_id"])
            row["maps"][m] = cam(x, class_idx=pred)          # hedef = modelin tahmin ettiği sınıf
            row["preds"][m] = pred
        cam.remove()
    scope = f" (tohum {seed})"
    plot_gradcam_grid(rows, figures / "gradcam_grid.png", title=gradcam_title(scope))
    cbam_rows = [{"image": r["image"], "case_id": r["case_id"], "true": r["true"], "note": r["note"],
                  "maps": cbam_spatial_maps(nets[CBAM_MODEL], x)} for r, x in zip(rows, inputs)]
    plot_cbam_maps(cbam_rows, figures / "cbam_spatial_maps.png", title=cbam_title(scope))
    # Sınıf başına ayrı şekiller: 16 satırlık şekil rapor sayfasında okunmaz; her biri o sınıfın 4 satırı
    for k, slug in enumerate(CLASS_SLUGS[:num_classes]):
        idx = [i for i, r in enumerate(rows) if r["true"] == k]
        cls_scope = f" — {CLASS_NAMES[k]} (tohum {seed})"
        plot_gradcam_grid([rows[i] for i in idx], figures / f"gradcam_grid_{slug}.png",
                          title=gradcam_title(cls_scope))
        plot_cbam_maps([cbam_rows[i] for i in idx], figures / f"cbam_spatial_maps_{slug}.png",
                       title=cbam_title(cls_scope))
    counts = sel["group"].value_counts()
    print(f"  Grad-CAM/CBAM: {len(sel)} görüntü ({counts.get('all_correct', 0)} üç model doğru, "
          f"{counts.get('cbam_wrong', 0)} CBAM yanlış)")

    # 2) Özellik uzayı: sınıflandırıcı girdisi, test kümesi, PCA ve t-SNE (CPU)
    loader = DataLoader(CBISDataset(test_df, image_dir, train=False, aug=cfg["augment"]),
                        batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"])
    feats, labels = {}, None
    for m in models:
        feats[m], y = extract_features(nets[m], loader, device)
        if labels is not None and not np.array_equal(labels, y):
            raise RuntimeError("Modeller arasında test etiketlerinin sırası farklı")
        labels = y
    for method, label in (("pca", "PCA"), ("tsne", "t-SNE")):
        emb = {m: embed_2d(feats[m], method) for m in models}
        plot_embedding(emb, labels, f"Son katman öncesi özellikler, {label} (test kümesi, n = {len(labels)}, tohum {seed})",
                       figures / f"embedding_{method}.png")
    print(f"  PCA/t-SNE: özellik boyutları {', '.join(f'{DISPLAY_NAMES[m]} {f.shape[1]}' for m, f in feats.items())}")

    # 3) Hata galerisi: macro F1'i en yüksek modelin yanlışları; her gerçek sınıftan tohumlu rastgele örnek
    best, best_f1 = best_model_by_macro_f1(aligned, models, num_classes)
    wrong = sample_wrong_by_class(aligned, best, GALLERY_PER_CLASS, num_classes, GALLERY_SEED)
    n_wrong = int((aligned[best] != aligned["y_true"]).sum())
    items = [{"image": read_gray(image_dir, cid), "case_id": cid, "true": int(y), "pred": int(p)}
             for cid, y, p in zip(wrong["case_id"], wrong["y_true"], wrong[best])]
    plot_error_gallery(items, figures / "error_gallery.png",
                       title=f"Hata galerisi: {DISPLAY_NAMES[best]} (en yüksek macro F1 = {best_f1:.3f}, tohum {seed})\n"
                             f"her gerçek sınıftan rastgele en çok {GALLERY_PER_CLASS} yanlış tahmin "
                             f"(tohum {GALLERY_SEED}); toplam {n_wrong} yanlış, {len(items)} gösterildi")
    print(f"  Hata galerisi: {DISPLAY_NAMES[best]} (macro F1 {best_f1:.3f}), "
          f"{len(items)}/{n_wrong} yanlış gösterildi")
    print(f"Şekiller: {figures}  ({time.perf_counter() - t0:.1f} s)")


if __name__ == "__main__":
    main()
