"""v2 protokolünü yalnızca DOĞRULAMA setiyle otomatik seçer (tasarım §6); test seti hiç okunmaz.

1. R1…R5 adımlarını sırayla DenseNet121 + tohum 42 ile eğitir (<out>/<adım>_densenet121_seed42/). Her adımın
   config'i, önceki adımların skorlarına uygulanan kabul kuralından (greedy_select) üretilir. Doğrulama macro
   F1'i best.pt ile TTA'sız ve TTA'lı ölçülür.
2. Kazanan ile ikinci adayı tohum 43 ile de eğitir; iki tohumun ortalamasıyla son seçimi yapar ve TTA kararını
   verir.
3. Yazar: <out>/search_results.csv, <out>/search_summary.json, <configs-out>/v2_chosen.yaml ve
   <configs-out>/hires448_chosen.yaml (448 px batch'i densenet121_cbam ile gerçek bir eğitim adımı denenerek seçilir).

Yeniden başlatılabilir: train_time.json'u olan adım yeniden eğitilmez (config'i beklenenle aynı olmalı), ölçülen
doğrulama sonuçları val_eval.json'dan okunur; yarım kalmış adım klasörü silinip baştan eğitilir.

Kullanım:
  python scripts/search.py --base configs/search_base.yaml --out outputs/search
  python scripts/search.py --base configs/search_base.yaml --out outputs/smoke_search --max-epochs 1 \\
      --min-epochs 1 --limit 64 --configs-out outputs/smoke_search/configs --outputs-root outputs/smoke_search
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPS'te olmayan işlem olursa CPU'ya düş

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data.dataset import make_loaders  # noqa: E402
from src.data.split import limit_per_split  # noqa: E402
from src.evaluate import compute_metrics, predict  # noqa: E402
from src.models.factory import build_model_from_cfg  # noqa: E402
from src.search import (HIRES_PROBE_MODEL, HIRES_SIZE, SEARCH_MODEL, SEARCH_SEED, STEPS, VERIFY_SEED,  # noqa: E402
                        apply_overrides, chosen_config, dump_config, greedy_select, hires_config, pdf_violations,
                        pick_batch, pick_final, release_memory, step_overrides, train_step_fits, tta_decision,
                        winner_and_runner_up)
from src.train import compute_class_weights, get_device, train_one_run  # noqa: E402

RESULT_COLUMNS = ["step", "seed", "overrides", "val_macro_f1", "val_acc", "val_macro_f1_tta", "val_acc_tta",
                  "accepted", "epochs_run", "best_epoch"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="configs/search_base.yaml")
    ap.add_argument("--out", default="outputs/search", help="adım klasörleri ve arama sonuçları")
    ap.add_argument("--configs-out", default="configs", help="v2_chosen.yaml ve hires448_chosen.yaml klasörü")
    ap.add_argument("--outputs-root", default="outputs",
                    help="seçilen config'lerdeki çıktı yollarının kökü (runs, predictions, …, hires448/…)")
    ap.add_argument("--max-epochs", type=int, help="yalnızca duman testi")
    ap.add_argument("--min-epochs", type=int, help="yalnızca duman testi")
    ap.add_argument("--limit", type=int, help="her kümeden en çok N örnek, sınıf başına eşit (yalnızca duman testi)")
    return ap.parse_args()


def training_config(cfg: dict, a: argparse.Namespace) -> dict:
    """Duman testi epoch sınırları yalnızca eğitime uygulanır; yazılan config'ler PDF değerleriyle kalır."""
    over = {}
    if a.max_epochs is not None:
        over["train.max_epochs"] = a.max_epochs
    if a.min_epochs is not None:
        over["train.min_epochs"] = a.min_epochs
    return apply_overrides(cfg, over)


def _jsonable(obj):
    return json.loads(json.dumps(obj))


def check_same_config(run_dir: Path, cfg: dict) -> None:
    """Tamamlanmış bir adım yeniden kullanılacaksa, eğitildiği config beklenenle aynı olmalı."""
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    diff = sorted(k for k, v in _jsonable(cfg).items() if saved.get(k) != v)
    if diff:
        sys.exit(f"HATA: {run_dir} başka bir config'le eğitilmiş (farklı bölümler: {', '.join(diff)}). "
                 f"Klasörü silip aramayı yeniden başlatın.")


class StepRunner:
    """Bir adımı (override'lar + tohum) eğitir ya da tamamlanmışsa yeniden kullanır; doğrulama sonucunu döndürür."""

    def __init__(self, train_cfg: dict, splits: pd.DataFrame, out: Path, device: torch.device):
        self.train_cfg, self.splits, self.out, self.device = train_cfg, splits, out, device
        self.weights = compute_class_weights(splits.loc[splits["split"] == "train", "label"],
                                             train_cfg["data"]["num_classes"])

    def run(self, step: str, overrides: dict, seed: int) -> dict:
        run_dir = self.out / f"{step}_{SEARCH_MODEL}_seed{seed}"
        cfg = apply_overrides(self.train_cfg, overrides)
        loaders = make_loaders(self.splits, Path(cfg["paths"]["processed_dir"]), cfg, seed)
        if (run_dir / "train_time.json").exists():
            check_same_config(run_dir, cfg)
            print(f"atlandı (tamamlanmış): {run_dir}", flush=True)
        else:
            if run_dir.exists():
                print(f"yarım kalmış adım baştan eğitiliyor: {run_dir}", flush=True)
                shutil.rmtree(run_dir)
            print(f"=== {step} tohum {seed}: {json.dumps(overrides, ensure_ascii=False)}", flush=True)
            train_one_run(SEARCH_MODEL, seed, cfg, loaders, self.weights, run_dir)
            release_memory(self.device)
        record = self._val_eval(run_dir, cfg, loaders["val"])
        tt = json.loads((run_dir / "train_time.json").read_text(encoding="utf-8"))
        return {"step": step, "seed": seed, "overrides": json.dumps(overrides, sort_keys=True), **record,
                "epochs_run": tt["epochs_run"], "best_epoch": tt["best_epoch"]}

    def _val_eval(self, run_dir: Path, cfg: dict, val_loader) -> dict:
        """best.pt ile doğrulama Accuracy ve macro F1 (TTA'sız ve TTA'lı); sonuç val_eval.json'da saklanır."""
        path = run_dir / "val_eval.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        model = build_model_from_cfg(SEARCH_MODEL, cfg, pretrained=False)
        model.load_state_dict(torch.load(run_dir / "best.pt", map_location=self.device))
        record = {}
        for suffix, tta in (("", False), ("_tta", True)):
            df = predict(model, val_loader, self.device, tta=tta)
            m = compute_metrics(df["y_true"], df["y_pred"], cfg["data"]["num_classes"])
            record[f"val_macro_f1{suffix}"], record[f"val_acc{suffix}"] = m["macro_f1"], m["accuracy"]
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return record


def choose_hires_batch(v2_cfg: dict, out: Path, device: torch.device) -> int:
    """448 px'te densenet121_cbam için batch; sonuç saklanır ki yeniden başlatmada değişmesin."""
    preferred = v2_cfg["train"]["batch_size"]
    cache = out / "hires_batch_probe.json"
    key = {"model": HIRES_PROBE_MODEL, "image_size": HIRES_SIZE, "preferred": preferred, "device": device.type}
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if {k: saved.get(k) for k in key} == key:
            print(f"448 px batch (kayıttan): {saved['batch_size']}", flush=True)
            return saved["batch_size"]
    probe_cfg = apply_overrides(v2_cfg, {"data.image_size": HIRES_SIZE})

    def fits(batch: int) -> bool:
        ok = train_step_fits(HIRES_PROBE_MODEL, probe_cfg, batch, device)
        print(f"448 px bellek denemesi: {HIRES_PROBE_MODEL}, batch {batch}, {device.type} → "
              f"{'sığdı' if ok else 'sığmadı'}", flush=True)
        return ok

    batch = pick_batch(fits, preferred)
    cache.write_text(json.dumps({**key, "batch_size": batch}, indent=2), encoding="utf-8")
    return batch


def write_config(path: Path, cfg: dict, header: str) -> None:
    problems = pdf_violations(cfg)
    if problems:
        sys.exit(f"HATA: {path} PDF değerlerini değiştiriyor: {'; '.join(problems)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_config(cfg, header), encoding="utf-8")


def main() -> None:
    a = parse_args()
    base = load_config(a.base)
    if apply_overrides(base, STEPS[0][1]) != base:
        sys.exit(f"HATA: {a.base} taban adımı ({STEPS[0][0]}) içermiyor: {STEPS[0][1]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(base["paths"]["splits"])
    if a.limit:
        splits = limit_per_split(splits, a.limit, base["data"]["num_classes"])
    device = get_device()
    runner = StepRunner(training_config(base, a), splits, out, device)
    print(f"Arama: {SEARCH_MODEL}, tohum {SEARCH_SEED}, {len(STEPS)} adım, cihaz {device}, "
          f"doğrulama örneği {int((splits['split'] == 'val').sum())}", flush=True)

    # 1) Açgözlü adımlar: her adımın config'i, önceki adımların skorlarına uygulanan kabul kuralından gelir
    records, scores = {}, {}
    for i, step in enumerate(STEPS):
        accepted_before, _ = greedy_select(scores, STEPS[:i])
        rec = runner.run(step[0], step_overrides(STEPS, accepted_before, step), SEARCH_SEED)
        records[(step[0], SEARCH_SEED)] = rec
        scores[step[0]] = rec["val_macro_f1"]
        print(f"{step[0]}: doğrulama macro F1 {rec['val_macro_f1']:.4f} (TTA {rec['val_macro_f1_tta']:.4f})",
              flush=True)
    accepted, rows = greedy_select(scores, STEPS)
    for r in rows:
        records[(r["step"], SEARCH_SEED)]["accepted"] = r["accepted"]

    # 2) Kazanan ve ikinci aday tohum 43 ile; iki tohumun ortalamasıyla son seçim ve TTA kararı
    winner, runner_up = winner_and_runner_up(rows)
    finalists = [r for r in (winner, runner_up) if r is not None]
    for r in finalists:
        records[(r["step"], VERIFY_SEED)] = runner.run(r["step"], r["overrides"], VERIFY_SEED)
    seeds = (SEARCH_SEED, VERIFY_SEED)
    candidates = {r["step"]: [records[(r["step"], s)]["val_macro_f1"] for s in seeds] for r in finalists}
    final = pick_final(candidates)
    final_overrides = next(r["overrides"] for r in finalists if r["step"] == final)
    f1_plain = [records[(final, s)]["val_macro_f1"] for s in seeds]
    f1_tta = [records[(final, s)]["val_macro_f1_tta"] for s in seeds]
    use_tta = tta_decision(f1_plain, f1_tta)

    # 3) Sonuçlar
    table = pd.DataFrame(list(records.values())).reindex(columns=RESULT_COLUMNS)
    table.to_csv(out / "search_results.csv", index=False)
    v2 = chosen_config(base, final_overrides, use_tta, a.outputs_root)
    configs_out = Path(a.configs_out)
    write_config(configs_out / "v2_chosen.yaml", v2,
                 f"v2 protokolü: scripts/search.py doğrulama setinde seçti (aday {final}, TTA "
                 f"{'açık' if use_tta else 'kapalı'}); test seti kullanılmadı. Elle değiştirmeyin; "
                 f"ayrıntı {out / 'search_summary.json'}.")
    hires_batch = choose_hires_batch(v2, out, device)
    write_config(configs_out / "hires448_chosen.yaml", hires_config(v2, hires_batch, a.outputs_root),
                 f"Ekstra: v2 protokolü 448 px girdiyle (batch {hires_batch}: {HIRES_PROBE_MODEL} ile "
                 f"{device.type} üzerinde bellek denemesiyle seçildi; v2 batch {v2['train']['batch_size']}).")
    summary = {"scores_seed42": scores, "accepted_overrides": accepted, "winner": winner["step"],
               "runner_up": runner_up["step"] if runner_up else None,
               "candidates": candidates, "final": final, "final_overrides": final_overrides,
               "tta": {"f1_plain": f1_plain, "f1_tta": f1_tta, "use_tta": use_tta},
               "hires_batch_size": hires_batch, "limit": a.limit,
               "max_epochs": a.max_epochs, "min_epochs": a.min_epochs}
    (out / "search_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nArama sonuçları (yalnızca doğrulama seti):")
    print(table.drop(columns="overrides").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nKabul edilenler (taban {STEPS[0][0]} üzerine): {json.dumps(accepted, ensure_ascii=False)}")
    print(f"Kazanan {winner['step']}, ikinci aday {summary['runner_up']}; "
          f"iki tohum ortalaması: {', '.join(f'{k} {sum(v) / len(v):.4f}' for k, v in candidates.items())}")
    print(f"Son seçim: {final}; TTA {'açık' if use_tta else 'kapalı'} "
          f"(ortalama {sum(f1_plain) / len(f1_plain):.4f} → {sum(f1_tta) / len(f1_tta):.4f}); "
          f"448 px batch {hires_batch}")
    print(f"Yazıldı: {out / 'search_results.csv'}, {configs_out / 'v2_chosen.yaml'}, "
          f"{configs_out / 'hires448_chosen.yaml'}")


if __name__ == "__main__":
    main()
