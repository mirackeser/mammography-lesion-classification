"""v2 protokol araması (yalnızca doğrulama seti): açgözlü adımlar, kabul kuralı, son seçim, TTA kararı.

Buradaki fonksiyonlar saf ve deterministiktir (train_step_fits hariç); scripts/search.py bunları kullanır.
Aynı skorlar her zaman aynı seçime götürür; yarıda kalan bir arama yeniden başlatıldığında aynı sonuca ulaşır.

Adım sırası (tasarım §6): R1 = izlenen ölçüt + zamanlayıcı (taban), R2 = + label smoothing,
R3 = en iyisi + weight decay + dropout, R4 = en iyisi + batch 16, R5 = en iyisi + güçlü artırma.
"""
from __future__ import annotations

import copy
import gc
from typing import Callable

import torch
import yaml
from torch import nn

from src.models.factory import build_model_from_cfg
from src.train import _sync, build_optimizer

SEARCH_MODEL = "densenet121"
SEARCH_SEED = 42
VERIFY_SEED = 43
ACCEPT_THRESHOLD = 0.005          # macro F1, 0,5 puan
TTA_THRESHOLD = 0.005
FALLBACK_BATCH = 16
HIRES_SIZE = 448
HIRES_PROBE_MODEL = "densenet121_cbam"    # üç model içinde 448'de en çok bellek isteyen
_EPS = 1e-9                       # eşik karşılaştırmasında kayan nokta payı (0,665 − 0,660 ≥ 0,005)

STEPS: list[tuple[str, dict]] = [
    ("R1", {"train.monitor": "val_macro_f1",
            "train.scheduler": {"type": "plateau", "factor": 0.5, "patience": 3, "min_lr": 1.0e-6}}),
    ("R2", {"train.label_smoothing": 0.1}),
    ("R3", {"train.weight_decay": 1.0e-4, "train.head_dropout": 0.3}),
    ("R4", {"train.batch_size": 16}),
    ("R5", {"augment.rotation_deg": 15, "augment.translate": 0.08, "augment.scale": [0.85, 1.15]}),
]

PDF_FIXED = {"train.lr": 1e-4, "train.min_epochs": 30, "train.max_epochs": 50}
PDF_BATCH_SIZES = (16, 32)
OUTPUT_DIRS = ("runs", "predictions", "tables", "figures")


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """cfg'nin derin kopyasına noktalı anahtarları ("train.lr") yazar; eksik ara sözlükler oluşturulur."""
    out = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        *parents, leaf = dotted.split(".")
        node = out
        for key in parents:
            node = node.setdefault(key, {})
            if not isinstance(node, dict):
                raise ValueError(f"{dotted!r}: {key!r} bir sözlük değil")
        node[leaf] = copy.deepcopy(value)
    return out


def step_overrides(steps: list[tuple[str, dict]], accepted_before: dict, step: tuple[str, dict]) -> dict:
    """Bir adımın tam override'ı: taban (ilk adım) + o ana kadar kabul edilenler + adımın kendisi."""
    return {**steps[0][1], **accepted_before, **step[1]}


def greedy_select(scores: dict[str, float], steps: list[tuple[str, dict]],
                  threshold: float = ACCEPT_THRESHOLD) -> tuple[dict, list[dict]]:
    """Açgözlü kabul kuralı.

    İlk adım tabandır ve her zaman kabul edilir; override'ı her adımda zaten geçerlidir ve `accepted`'a girmez.
    Sonraki bir adım, o ana kadarki en iyi değeri en az `threshold` geçerse kabul edilir ve override'ı
    sonraki adımlara taşınır. Dönen değerler: (kabul edilen override'lar, adım başına bir satır).
    """
    accepted: dict = {}
    best = None
    rows = []
    for i, step in enumerate(steps):
        name = step[0]
        overrides = step_overrides(steps, accepted, step)
        f1 = scores[name]
        ok = i == 0 or f1 - best >= threshold - _EPS
        if ok:
            best = f1
            if i > 0:
                accepted = {**accepted, **step[1]}
        rows.append({"step": name, "overrides": overrides, "val_macro_f1": f1, "accepted": ok})
    return accepted, rows


def winner_and_runner_up(rows: list[dict]) -> tuple[dict, dict | None]:
    """Kazanan: kabul edilen son adım (en iyi değeri en son o yükseltti).
    İkinci aday: override kümesi kazanandan farklı adımlar içinde doğrulama F1'i en yüksek olan
    (eşitlikte adım sırasında önce gelen). Kazanan en yüksekse bu, ikinci en yüksek F1'dir."""
    winner = [r for r in rows if r["accepted"]][-1]
    others = [r for r in rows if r["overrides"] != winner["overrides"]]
    runner = max(others, key=lambda r: r["val_macro_f1"]) if others else None
    return winner, runner


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def pick_final(candidates: dict[str, list[float]]) -> str:
    """Aday adı → tohum F1'leri. Ortalaması en yüksek aday; eşitlikte ilk sıradaki."""
    if not candidates:
        raise ValueError("aday yok")
    return max(candidates, key=lambda name: _mean(candidates[name]))   # max eşitlikte ilkini döndürür


def tta_decision(f1_plain: list[float], f1_tta: list[float], threshold: float = TTA_THRESHOLD) -> bool:
    """TTA, aynı checkpoint'lerde ortalama doğrulama macro F1'ini en az `threshold` artırıyorsa açılır."""
    if len(f1_plain) != len(f1_tta) or not f1_plain:
        raise ValueError("TTA'lı ve TTA'sız F1 listeleri aynı uzunlukta ve boş olmamalı")
    return _mean(f1_tta) - _mean(f1_plain) >= threshold - _EPS


def pick_batch(try_fn: Callable[[int], bool], preferred: int) -> int:
    """Önce `preferred`, sığmazsa 16 denenir; hiçbiri sığmazsa RuntimeError."""
    for batch in dict.fromkeys((preferred, FALLBACK_BATCH)):
        if try_fn(batch):
            return batch
    raise RuntimeError(f"Ne batch {preferred} ne batch {FALLBACK_BATCH} belleğe sığıyor")


def is_out_of_memory(err: BaseException) -> bool:
    return "out of memory" in str(err).lower()


def release_memory(device: torch.device) -> None:
    """Python çöp toplama + hızlandırıcı önbelleğinin boşaltılması (eğitimler/denemeler arasında)."""
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def train_step_fits(model_name: str, cfg: dict, batch_size: int, device: torch.device) -> bool:
    """Rastgele girdiyle tek bir gerçek eğitim adımı (ileri + geri + Adam) dener.

    Bellek yetmezse (mesajında "out of memory" geçen RuntimeError) False; başka hatalar yükseltilir.
    Her denemeden sonra önbellek boşaltılır.
    """
    size = cfg["data"]["image_size"]
    model = optimizer = x = y = loss = None
    try:
        model = build_model_from_cfg(model_name, cfg, pretrained=False).to(device).train()
        optimizer = build_optimizer(model, cfg["train"])
        x = torch.randn(batch_size, 3, size, size, device=device)
        y = torch.randint(0, cfg["data"]["num_classes"], (batch_size,), device=device)
        loss = nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        _sync(device)
        return True
    except RuntimeError as err:
        if not is_out_of_memory(err):
            raise
        return False
    finally:
        del model, optimizer, x, y, loss                     # tensör referanslarını bırak
        release_memory(device)


def _get(cfg: dict, dotted: str):
    node = cfg
    for key in dotted.split("."):
        node = node[key]
    return node


def pdf_violations(cfg: dict) -> list[str]:
    """PDF'in sabitlediği değerlerden sapmalar (boş liste = uyumlu)."""
    out = [f"{k} = {_get(cfg, k)!r} (PDF: {v!r})" for k, v in PDF_FIXED.items() if _get(cfg, k) != v]
    if cfg["train"]["batch_size"] not in PDF_BATCH_SIZES:
        out.append(f"train.batch_size = {cfg['train']['batch_size']!r} (PDF: {PDF_BATCH_SIZES})")
    return out


def _output_paths(prefix: str) -> dict:
    return {f"paths.{d}_dir": f"{prefix}/{d}" for d in OUTPUT_DIRS}


def chosen_config(base: dict, overrides: dict, tta: bool, outputs_root: str = "outputs") -> dict:
    """Seçilen v2 protokolü, ana çıktı yollarıyla (outputs_root/runs …, data/processed/224)."""
    return apply_overrides(base, {**overrides, "eval.tta": tta, **_output_paths(outputs_root),
                                  "paths.logs_dir": f"{outputs_root}/logs",
                                  "paths.processed_dir": "data/processed/224"})


def hires_config(chosen: dict, batch_size: int, outputs_root: str = "outputs") -> dict:
    """Aynı v2 protokolü 448 px girdiyle; yalnızca girdi boyutu, önbellek, çıktı yolları ve batch değişir."""
    return apply_overrides(chosen, {"data.image_size": HIRES_SIZE, "train.batch_size": batch_size,
                                    "paths.processed_dir": f"data/processed/{HIRES_SIZE}",
                                    **_output_paths(f"{outputs_root}/hires{HIRES_SIZE}"),
                                    "paths.logs_dir": f"{outputs_root}/logs"})


def dump_config(cfg: dict, header: str) -> str:
    """YAML metni; her başlık satırı '# ' ile en üste yazılır."""
    comment = "".join(f"# {line}\n" for line in header.splitlines())
    return comment + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
