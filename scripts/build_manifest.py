"""Manifest'i üretir: python scripts/build_manifest.py [--config config.yaml]

Çıktılar: data/manifest.csv, data/exclusions.csv, outputs/tables/class_counts.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_raw_root  # noqa: E402
from src.data.manifest import CASE_FILES, build_manifest, class_count_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    cfg = load_config(ap.parse_args().config)
    raw = resolve_raw_root(cfg)

    manifest, exclusions = build_manifest(raw)
    total = sum(len(pd.read_csv(raw / "csv" / f)) for f, _, _ in CASE_FILES)
    assert len(manifest) + len(exclusions) == total, "Satır muhasebesi tutmuyor"

    for key, df in [("manifest", manifest), ("exclusions", exclusions)]:
        Path(cfg["paths"][key]).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cfg["paths"][key], index=False)
    tables = Path(cfg["paths"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    counts = class_count_table(manifest)
    counts.to_csv(tables / "class_counts.csv", index=False)

    print(f"Toplam CSV satırı: {total} | manifest: {len(manifest)} | dışlanan: {len(exclusions)} "
          f"(%{100 * len(exclusions) / total:.2f})")
    if len(exclusions):
        print(exclusions["reason"].value_counts().to_string())
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
