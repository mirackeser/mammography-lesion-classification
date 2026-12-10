import copy

import pytest
import torch
import yaml

from src.config import load_config
from src.search import (ACCEPT_THRESHOLD, STEPS, apply_overrides, chosen_config, dump_config, greedy_select,
                        hires_config, is_out_of_memory, pdf_violations, pick_batch, pick_final, step_overrides,
                        train_step_fits, tta_decision, winner_and_runner_up)

R1, R2, R3, R4, R5 = (dict(ov) for _, ov in STEPS)
SCORES = {"R1": .660, "R2": .663, "R3": .672, "R4": .670, "R5": .679}


def test_search_steps_match_constraints():
    assert STEPS == [
        ("R1", {"train.monitor": "val_macro_f1",
                "train.scheduler": {"type": "plateau", "factor": 0.5, "patience": 3, "min_lr": 1.0e-6}}),
        ("R2", {"train.label_smoothing": 0.1}),
        ("R3", {"train.weight_decay": 1.0e-4, "train.head_dropout": 0.3}),
        ("R4", {"train.batch_size": 16}),
        ("R5", {"augment.rotation_deg": 15, "augment.translate": 0.08, "augment.scale": [0.85, 1.15]}),
    ]
    assert ACCEPT_THRESHOLD == 0.005


def test_apply_overrides_dotted_and_deepcopy():
    cfg = {"train": {"lr": 1e-4, "batch_size": 32}, "augment": {"scale": [0.9, 1.1]}}
    before = copy.deepcopy(cfg)
    out = apply_overrides(cfg, {"train.batch_size": 16, "augment.scale": [0.85, 1.15], "eval.tta": True})
    assert out == {"train": {"lr": 1e-4, "batch_size": 16}, "augment": {"scale": [0.85, 1.15]}, "eval": {"tta": True}}
    assert cfg == before                                              # girdi değişmez
    out = apply_overrides(cfg, STEPS[4][1])
    out["augment"]["scale"].append(9)                                 # değerler de kopyalanır: STEPS bozulmaz
    assert STEPS[4][1]["augment.scale"] == [0.85, 1.15]
    with pytest.raises(ValueError):
        apply_overrides({"train": 3}, {"train.lr": 1})                # dict olmayan ara düğüm


def test_step_overrides_accumulate():
    assert step_overrides(STEPS, {}, STEPS[0]) == R1
    assert step_overrides(STEPS, {}, STEPS[1]) == {**R1, **R2}        # taban her adımda geçerli
    assert step_overrides(STEPS, R3, STEPS[4]) == {**R1, **R3, **R5}


def test_greedy_select_threshold():
    accepted, rows = greedy_select(SCORES, STEPS, threshold=0.005)
    assert accepted == {**R3, **R5}                                   # R1 taban; R2 (+0,003) ve R4 reddedildi
    assert [(r["step"], r["accepted"]) for r in rows] == [
        ("R1", True), ("R2", False), ("R3", True), ("R4", False), ("R5", True)]
    assert [r["val_macro_f1"] for r in rows] == list(SCORES.values())
    assert rows[3]["overrides"] == {**R1, **R3, **R4}                 # R4, kabul edilen R3'ün üzerine denendi
    assert rows[4]["overrides"] == {**R1, **R3, **R5}
    # eşik tam sınırda kabul edilir (kayan nokta hatasına rağmen)
    acc, _ = greedy_select({"R1": .660, "R2": .665, "R3": 0, "R4": 0, "R5": 0}, STEPS)
    assert acc == R2
    # saf ve deterministik: aynı girdiyle aynı sonuç, girdiler değişmez
    snapshot = copy.deepcopy(STEPS)
    assert greedy_select(dict(SCORES), STEPS) == greedy_select(dict(SCORES), STEPS) and STEPS == snapshot


def test_greedy_select_prefix_matches_full_run():
    """Arama betiği her adımın config'ini önceki adımların skorlarıyla greedy_select'ten üretir."""
    _, full = greedy_select(SCORES, STEPS)
    for i, step in enumerate(STEPS):
        acc, _ = greedy_select({n: SCORES[n] for n, _ in STEPS[:i]}, STEPS[:i])
        assert step_overrides(STEPS, acc, step) == full[i]["overrides"]


def test_winner_and_runner_up():
    _, rows = greedy_select(SCORES, STEPS)
    win, run = winner_and_runner_up(rows)
    assert (win["step"], run["step"]) == ("R5", "R3")
    # kazanan en yüksek değilse: ikinci aday, kazanandan farklı override'ı olan en yüksek F1'li adım
    _, rows = greedy_select({"R1": .660, "R2": .664, "R3": .650, "R4": .640, "R5": .630}, STEPS)
    win, run = winner_and_runner_up(rows)
    assert (win["step"], run["step"]) == ("R1", "R2")
    _, rows = greedy_select({"R1": .5}, STEPS[:1])
    assert winner_and_runner_up(rows)[1] is None


def test_pick_final_mean_and_tie():
    assert pick_final({"R5": [.67, .66], "R3": [.68, .66]}) == "R3"
    assert pick_final({"R5": [.67, .65], "R3": [.65, .67]}) == "R5"   # eşitlikte ilk sıradaki
    with pytest.raises(ValueError):
        pick_final({})


def test_tta_decision_threshold():
    assert tta_decision([.660, .670], [.666, .674]) is True           # ortalama +0,005
    assert tta_decision([.660, .670], [.664, .670]) is False          # +0,002
    assert tta_decision([.66], [.60]) is False
    with pytest.raises(ValueError):
        tta_decision([.66, .67], [.66])


def test_pick_batch_prefers_requested():
    tried = []
    assert pick_batch(lambda b: tried.append(b) or True, 32) == 32 and tried == [32]


def test_pick_batch_falls_back_to_16():
    tried = []
    assert pick_batch(lambda b: tried.append(b) or b <= 16, 32) == 16 and tried == [32, 16]


def test_pick_batch_raises_when_none_fit():
    tried = []
    with pytest.raises(RuntimeError):
        pick_batch(lambda b: tried.append(b) or False, 32)
    assert tried == [32, 16]
    tried.clear()
    with pytest.raises(RuntimeError):
        pick_batch(lambda b: tried.append(b) or False, 16)
    assert tried == [16]                                              # aynı boyut iki kez denenmez


def test_is_out_of_memory():
    assert is_out_of_memory(RuntimeError("MPS backend out of memory (MPS allocated: 17 GB)"))
    assert is_out_of_memory(RuntimeError("CUDA Out Of Memory"))
    assert not is_out_of_memory(RuntimeError("shape mismatch"))


def test_train_step_fits_runs_one_step_on_cpu():
    cfg = {"data": {"num_classes": 4, "image_size": 32}, "cbam": {"reduction": 16, "kernel_size": 7},
           "train": {"lr": 1e-4}}
    assert train_step_fits("densenet121_cbam", cfg, 2, torch.device("cpu")) is True


@pytest.fixture
def base() -> dict:
    return load_config("configs/search_base.yaml")


def test_search_base_is_v1_plus_r1(base):
    assert apply_overrides(base, R1) == base                          # R1 tabanda zaten var
    assert base["eval"] == {"tta": False}
    assert pdf_violations(base) == []
    for k in ("label_smoothing", "weight_decay", "head_dropout"):
        assert k not in base["train"]                                 # v1 varsayılanları
    assert base["paths"]["processed_dir"] == "data/processed/224" and base["data"]["image_size"] == 224


def test_pdf_violations():
    cfg = {"train": {"lr": 1e-4, "batch_size": 16, "min_epochs": 30, "max_epochs": 50}, "data": {"image_size": 224}}
    assert pdf_violations(cfg) == []
    bad = apply_overrides(cfg, {"train.lr": 1e-3, "train.batch_size": 8, "train.max_epochs": 5})
    assert len(pdf_violations(bad)) == 3


def test_chosen_and_hires_configs(base):
    ov = {**R1, **R3}
    v2 = chosen_config(base, ov, tta=True, outputs_root="outputs")
    assert v2["train"]["head_dropout"] == 0.3 and v2["train"]["weight_decay"] == 1e-4 and v2["eval"]["tta"] is True
    assert {k: v2["paths"][k] for k in ("runs_dir", "predictions_dir", "tables_dir", "figures_dir", "logs_dir",
                                        "processed_dir")} == {
        "runs_dir": "outputs/runs", "predictions_dir": "outputs/predictions", "tables_dir": "outputs/tables",
        "figures_dir": "outputs/figures", "logs_dir": "outputs/logs", "processed_dir": "data/processed/224"}
    hi = hires_config(v2, batch_size=16, outputs_root="outputs")
    assert hi["data"]["image_size"] == 448 and hi["train"]["batch_size"] == 16
    assert hi["paths"]["processed_dir"] == "data/processed/448" and hi["paths"]["runs_dir"] == "outputs/hires448/runs"
    assert hi["paths"]["figures_dir"] == "outputs/hires448/figures" and hi["paths"]["logs_dir"] == "outputs/logs"
    assert {k: v for k, v in hi["train"].items() if k != "batch_size"} == \
        {k: v for k, v in v2["train"].items() if k != "batch_size"}  # protokol aynen
    assert v2["data"]["image_size"] == 224                            # girdi değişmez
    smoke = chosen_config(base, ov, tta=False, outputs_root="outputs/smoke_search")
    assert smoke["paths"]["runs_dir"] == "outputs/smoke_search/runs"


def test_dump_config_header_and_roundtrip(base):
    text = dump_config(base, "v2 protokolü\nikinci satır")
    assert text.startswith("# v2 protokolü\n# ikinci satır\n")
    assert yaml.safe_load(text) == base
