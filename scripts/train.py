"""Bir modeli bir tohumla eğitir.

Kullanım:
  python scripts/train.py --model densenet121 --seed 42
  python scripts/train.py --model densenet121_cbam --seed 42 --max-epochs 2 --min-epochs 1 --out outputs/smoke
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPS'te olmayan işlem olursa CPU'ya düş

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.dataset import make_loaders  # noqa: E402
from src.data.split import limit_per_split  # noqa: E402
from src.models.factory import MODEL_NAMES  # noqa: E402
from src.train import compute_class_weights, train_one_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--min-epochs", type=int)
    ap.add_argument("--limit", type=int, help="her kümeden en çok N örnek, sınıf başına eşit (yalnızca duman testi)")
    ap.add_argument("--out", help="çıktı klasörü (varsayılan outputs/runs/<model>_seed<k>)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.max_epochs is not None:
        cfg["train"]["max_epochs"] = a.max_epochs
    if a.min_epochs is not None:
        cfg["train"]["min_epochs"] = a.min_epochs

    splits = pd.read_csv(cfg["paths"]["splits"])
    if a.limit:
        splits = limit_per_split(splits, a.limit, cfg["data"]["num_classes"])
    loaders = make_loaders(splits, Path(cfg["paths"]["processed_dir"]), cfg, a.seed)
    weights = compute_class_weights(splits.loc[splits["split"] == "train", "label"], cfg["data"]["num_classes"])
    print(f"Sınıf ağırlıkları (yalnızca eğitimden): {[round(w, 3) for w in weights.tolist()]}")

    out = Path(a.out) if a.out else Path(cfg["paths"]["runs_dir"]) / f"{a.model}_seed{a.seed}"
    summary = train_one_run(a.model, a.seed, cfg, loaders, weights, out)
    print(summary)


if __name__ == "__main__":
    main()
