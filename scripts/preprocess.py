"""224×224 önbelleğini üretir: python scripts/preprocess.py [--config config.yaml]"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_raw_root  # noqa: E402
from src.data.preprocess import build_cache  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = load_config(ap.parse_args().config)
    manifest = pd.read_csv(cfg["paths"]["manifest"])
    out = Path(cfg["paths"]["processed_dir"])
    written = build_cache(manifest, out, resolve_raw_root(cfg), cfg["data"]["image_size"])
    print(f"Yazılan: {written} | önbellekte toplam: {len(list(out.glob('*.png')))} | manifest: {len(manifest)}")


if __name__ == "__main__":
    main()
