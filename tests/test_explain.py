"""Açıklanabilirlik testleri: Grad-CAM, CBAM haritaları, özellik çıkarma, PCA/t-SNE, görüntü seçimi, şekiller."""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from src.explain import (GradCAM, align_predictions, best_model_by_macro_f1, cbam_spatial_maps, embed_2d,
                         extract_features, sample_wrong_by_class, select_cases)
from src.models.factory import MODEL_NAMES, build_model
from src.viz_explain import (overlay_heatmap, plot_cbam_maps, plot_embedding, plot_error_gallery,
                             plot_gradcam_grid)


# --- Temel testler ---

@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_shape_and_range(name):
    m = build_model(name, pretrained=False).eval(); cam = GradCAM(m, m.features)
    h = cam(torch.randn(1, 3, 224, 224)); cam.remove()
    assert h.shape == (224, 224) and h.min() >= 0 and h.max() <= 1 and np.isfinite(h).all()


def test_cbam_spatial_maps_four_maps():
    maps = cbam_spatial_maps(build_model("densenet121_cbam", pretrained=False).eval(), torch.randn(1, 3, 224, 224))
    assert len(maps) == 4 and all(mp.shape == (224, 224) for mp in maps)


@pytest.mark.parametrize("name,dim", [("densenet121", 1024), ("efficientnet_b0", 1280), ("densenet121_cbam", 1024)])
def test_extract_features_dims(name, dim, tiny_eval_loader):
    f, y = extract_features(build_model(name, pretrained=False).eval(), tiny_eval_loader, torch.device("cpu"))
    assert f.shape == (len(y), dim)


@pytest.mark.parametrize("method", ["pca", "tsne"])
def test_embed_2d(method):
    assert embed_2d(np.random.default_rng(0).normal(size=(60, 64)), method).shape == (60, 2)


# --- Grad-CAM: kancasız referansla karşılaştırma ---

def _cam_from(act, grad, size):
    """Grad-CAM tanımı: α_k = ortalama(∂y_c/∂A_k), harita = ReLU(Σ α_k A_k), bilinear büyütme, en büyüğe bölme."""
    w = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0].detach()
    assert cam.max() > 0, "referans harita tamamen sıfır; test anlamsız olurdu"
    return (cam / cam.max()).numpy()


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("class_idx", [None, 3])
def test_gradcam_matches_hook_free_reference(name, class_idx):
    torch.manual_seed(0)
    m = build_model(name, pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    cam = GradCAM(m, m.features)
    h = cam(x, class_idx)
    cam.remove()

    # Kancasız referans: A = modelin gerçekten havuzladığı harita (kanca yok, yerinde işlem yok).
    f = m.features(x)
    f.retain_grad()
    if name == "efficientnet_b0":
        r = f                                                   # SiLU sonrası harita doğrudan havuzlanır
        logits = m.classifier(torch.flatten(m.avgpool(r), 1))
    else:
        r = F.relu(f)                                           # DenseNet: features çıktısının ReLU'su havuzlanır
        r.retain_grad()
        logits = m.classifier(torch.flatten(F.adaptive_avg_pool2d(r, 1), 1))
    with torch.no_grad():
        assert torch.allclose(logits, m(x), atol=1e-5)          # referans yol modelin kendi forward'ı ile aynı
    c = int(logits.argmax(1)) if class_idx is None else class_idx
    logits[0, c].backward()
    ref = _cam_from(r, r.grad, x.shape[-2:])
    np.testing.assert_allclose(h, ref, rtol=1e-4, atol=1e-5)

    if name != "efficientnet_b0":
        # Testin ayırt edici olduğunu göster: ReLU ÖNCESİ haritayı (norm5 çıktısı) hedef almak farklı sonuç verir.
        assert not np.allclose(_cam_from(f, f.grad, x.shape[-2:]), h, atol=1e-3)


def test_gradcam_under_no_grad_and_clean_remove():
    torch.manual_seed(0)
    m = build_model("densenet121", pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    flags = [p.requires_grad for p in m.parameters()]
    cam = GradCAM(m, m.features)
    h_free = cam(x, class_idx=1)
    with torch.no_grad():
        h_ng = cam(x, class_idx=1)
    cam.remove()
    np.testing.assert_allclose(h_ng, h_free, rtol=1e-5, atol=1e-6)
    assert h_ng.max() == pytest.approx(1.0)
    assert all(not mod._forward_hooks and not mod._backward_hooks and not mod._forward_pre_hooks
               for mod in m.modules())
    assert [p.requires_grad for p in m.parameters()] == flags
    assert all(p.grad is None for p in m.parameters())
    assert not x.requires_grad


def test_gradcam_frozen_model_and_zero_map():
    torch.manual_seed(0)
    m = build_model("densenet121", pretrained=False).eval()
    x = torch.randn(1, 3, 224, 224)
    cam = GradCAM(m, m.features)
    trainable = [cam(x, c) for c in range(4)]
    m.requires_grad_(False)
    frozen = [cam(x, c) for c in range(4)]                     # donmuş parametrelerle de gradyan alınır
    for a, b in zip(trainable, frozen):
        np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-6)
    assert max(h.max() for h in frozen) == pytest.approx(1.0)
    assert not any(p.requires_grad for p in m.parameters())
    m.classifier.weight.zero_()                                # skor özelliklere bağlı değil → gradyan 0
    h = cam(x, 2)
    cam.remove()
    assert np.isfinite(h).all() and (h == 0).all()


# --- CBAM haritaları ve özellikler ---

def test_cbam_spatial_maps_read_module_maps():
    torch.manual_seed(0)
    m = build_model("densenet121_cbam", pretrained=False).eval()
    maps = cbam_spatial_maps(m, torch.randn(1, 3, 224, 224))
    sizes = [getattr(m.features, f"cbam{i}").last_spatial_map.shape[-1] for i in range(1, 5)]
    assert sizes == [56, 28, 14, 7]
    native = m.features.cbam4.last_spatial_map
    expected = F.interpolate(native, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    np.testing.assert_allclose(maps[3], expected, rtol=1e-6)
    assert all(0 < mp.min() and mp.max() < 1 for mp in maps)  # sigmoid değerleri korunur (normalize edilmez)


def test_cbam_spatial_maps_rejects_model_without_cbam():
    with pytest.raises(ValueError):
        cbam_spatial_maps(build_model("densenet121", pretrained=False).eval(), torch.randn(1, 3, 224, 224))


def test_extract_features_are_classifier_inputs(tiny_eval_loader):
    torch.manual_seed(0)
    m = build_model("densenet121", pretrained=False).eval()
    f, y = extract_features(m, tiny_eval_loader, torch.device("cpu"))
    x = torch.cat([b for b, _ in tiny_eval_loader])
    with torch.no_grad():
        manual = torch.flatten(F.adaptive_avg_pool2d(F.relu(m.features(x)), 1), 1).numpy()
    assert f.dtype == np.float32 and y.tolist() == [0, 1, 2, 3]
    np.testing.assert_allclose(f, manual, rtol=1e-4, atol=1e-5)
    assert all(not mod._forward_hooks for mod in m.modules())


def test_embed_2d_small_n_deterministic_and_unknown_method():
    x = np.random.default_rng(1).normal(size=(10, 16))
    a, b = embed_2d(x, "tsne", seed=3), embed_2d(x, "tsne", seed=3)
    assert a.shape == (10, 2) and np.allclose(a, b)
    with pytest.raises(ValueError):
        embed_2d(x, "umap")


# --- Görüntü seçimi ---

def _pred_frames():
    """Sırasız case_id'ler; sınıf 0'da 2'den fazla aday var, sınıf 2–3 hiç yok."""
    ids = ["e", "a", "d", "b", "c", "f", "aa"]
    y = [0, 0, 0, 0, 0, 1, 0]
    p = {"densenet121":      [0, 0, 0, 0, 0, 1, 0],
         "efficientnet_b0":  [0, 0, 0, 2, 0, 1, 0],
         "densenet121_cbam": [0, 0, 3, 0, 1, 0, 2]}
    return {m: pd.DataFrame({"case_id": ids, "y_true": y, "y_pred": v}) for m, v in p.items()}


def test_align_and_select_cases():
    al = align_predictions(_pred_frames())
    assert al["case_id"].tolist() == ["a", "aa", "b", "c", "d", "e", "f"]
    assert al.loc[al.case_id == "d", "densenet121_cbam"].item() == 3
    sel = select_cases(al, list(MODEL_NAMES))
    # sınıf 0: tam doğru a, e (b'de EfficientNet yanlış); CBAM yanlış aa, c (d üçüncü olduğu için alınmaz)
    # sınıf 1: tam doğru yok; CBAM yanlış f
    assert list(zip(sel.case_id, sel.group)) == [("a", "all_correct"), ("e", "all_correct"),
                                                 ("aa", "cbam_wrong"), ("c", "cbam_wrong"), ("f", "cbam_wrong")]


def test_align_predictions_rejects_mismatch():
    frames = _pred_frames()
    frames["efficientnet_b0"] = frames["efficientnet_b0"].iloc[1:]
    with pytest.raises(ValueError):
        align_predictions(frames)
    frames = _pred_frames()
    frames["densenet121"].loc[0, "y_true"] = 3
    with pytest.raises(ValueError):
        align_predictions(frames)


def test_best_model_by_macro_f1():
    al = align_predictions(_pred_frames())
    best, score = best_model_by_macro_f1(al, list(MODEL_NAMES))
    # labels 0..3, zero_division=0: örneği olmayan sınıf 2 ve 3 F1 = 0 sayılır → (1 + 1 + 0 + 0) / 4
    assert best == "densenet121" and score == pytest.approx(0.5)


def _wrong_table():
    """case_id sırası bütün sınıf-3 örneklerini başa koyar (eski ilk-16 seçimini yanıltan düzen)."""
    rows = []
    for i in range(10):                                  # sınıf 3: hepsi yanlış
        rows.append((f"a{i:02d}", 3, 0))
    for c in (0, 1, 2):
        for i in range(6):                               # her sınıf: 3 doğru, 3 yanlış
            rows.append((f"b{c}{i:02d}", c, c if i < 3 else (c + 1) % 4))
    rows.append(("c_only_ok", 2, 2))
    return pd.DataFrame(rows, columns=["case_id", "y_true", "m"]).sort_values("case_id").reset_index(drop=True)


def test_sample_wrong_by_class_is_representative_and_deterministic():
    al = _wrong_table()
    sel = sample_wrong_by_class(al, "m", per_class=2, num_classes=4, seed=0)
    assert (sel["m"] != sel["y_true"]).all()
    assert sel["y_true"].tolist() == sorted(sel["y_true"].tolist())            # gerçek sınıfa göre sıralı
    assert sel["y_true"].value_counts().sort_index().to_dict() == {0: 2, 1: 2, 2: 2, 3: 2}
    again = sample_wrong_by_class(al, "m", per_class=2, num_classes=4, seed=0)
    pd.testing.assert_frame_equal(sel, again)
    other = sample_wrong_by_class(al, "m", per_class=2, num_classes=4, seed=1)
    assert sel["case_id"].tolist() != other["case_id"].tolist()                # tohum gerçekten etkili


def test_sample_wrong_by_class_fewer_errors_than_quota_and_no_errors():
    al = pd.DataFrame({"case_id": ["a", "b", "c"], "y_true": [0, 1, 1], "m": [1, 1, 0]})
    sel = sample_wrong_by_class(al, "m", per_class=4)
    assert sel["case_id"].tolist() == ["a", "c"]                                # sınıf 0: 1, sınıf 1: 1 (b doğru)
    assert sample_wrong_by_class(al.assign(m=al["y_true"]), "m").empty


# --- Şekiller ---

def _img(seed=0, size=32):
    return np.random.default_rng(seed).integers(0, 255, (size, size), dtype=np.uint8)


def _heat(seed=0, size=32):
    return np.random.default_rng(seed).random((size, size))


def _ok(p):
    assert p.exists() and p.stat().st_size > 0


def test_overlay_heatmap():
    g, h = _img(), _heat()
    out = overlay_heatmap(g, h)
    assert out.shape == (32, 32, 3) and out.min() >= 0 and out.max() <= 1
    np.testing.assert_allclose(overlay_heatmap(g, h, alpha=0.0), np.repeat(g[..., None] / 255, 3, axis=2))
    with pytest.raises(ValueError):
        overlay_heatmap(g, _heat(size=16))


def test_plot_gradcam_grid(tmp_path):
    rows = [{"image": _img(i), "case_id": f"c{i}", "true": i, "note": "CBAM yanlış",
             "maps": {m: _heat(i + k) for k, m in enumerate(MODEL_NAMES)},
             "preds": {m: (i + k) % 4 for k, m in enumerate(MODEL_NAMES)}} for i in range(3)]
    _ok(plot_gradcam_grid(rows, tmp_path / "g.png"))
    _ok(plot_gradcam_grid([], tmp_path / "g0.png"))


def test_plot_cbam_maps(tmp_path):
    rows = [{"image": _img(i), "case_id": f"c{i}", "true": i, "note": "üç model doğru",
             "maps": [0.4 + 0.2 * _heat(i + k) for k in range(4)]} for i in range(2)]
    _ok(plot_cbam_maps(rows, tmp_path / "c.png"))
    _ok(plot_cbam_maps([], tmp_path / "c0.png"))


def test_plot_cbam_maps_fixed_scale_not_stretched(tmp_path, monkeypatch):
    """Sabit (0.5) ve neredeyse düz (0.497–0.501) haritalar gerilmeden, ham sigmoid değeriyle çizilmeli."""
    import matplotlib.pyplot as plt
    import src.viz_explain as ve

    captured = {}

    def keep(fig, out_path):
        captured["fig"] = fig
        return out_path

    monkeypatch.setattr(ve, "save_figure", keep)
    img = _img()
    flat, near_flat = np.full((32, 32), 0.5), 0.497 + 0.004 * _heat()
    maps = [flat, near_flat, flat, near_flat]
    ve.plot_cbam_maps([{"image": img, "case_id": "c0", "true": 0, "maps": maps}], tmp_path / "c.png")
    fig = captured["fig"]
    panels = fig.axes[1:5]                                     # 0: orijinal, 1–4: CBAM 1–4, sonra renk çubuğu
    for ax, mp in zip(panels, maps):
        np.testing.assert_allclose(np.asarray(ax.images[0].get_array()), overlay_heatmap(img, mp), atol=1e-6)
    assert [ax.get_title() for ax in panels] == ["0.500–0.500", "0.497–0.501", "0.500–0.500", "0.497–0.501"]
    cbar = fig.axes[-1]
    assert cbar.get_xlabel() == "Uzamsal dikkat (sigmoid)" and cbar.get_xlim() == (0.0, 1.0)
    plt.close(fig)


def test_plot_embedding(tmp_path):
    rng = np.random.default_rng(0)
    emb = {m: rng.normal(size=(12, 2)) for m in MODEL_NAMES}
    _ok(plot_embedding(emb, np.arange(12) % 4, "Deneme", tmp_path / "e.png"))


def test_plot_error_gallery(tmp_path):
    items = [{"image": _img(i), "case_id": f"c{i}", "true": i % 4, "pred": (i + 1) % 4} for i in range(6)]
    _ok(plot_error_gallery(items, tmp_path / "eg.png", title="Deneme"))
    _ok(plot_error_gallery([], tmp_path / "eg0.png"))


# --- F1/F5: başlık parametreleri ---

def _capture(monkeypatch):
    import src.viz_explain as ve
    box = {}
    monkeypatch.setattr(ve, "save_figure", lambda fig, out_path: box.setdefault("fig", fig) and out_path)
    return box


def test_gradcam_and_cbam_title_argument(tmp_path, monkeypatch):
    box = _capture(monkeypatch)
    g_rows = [{"image": _img(0), "case_id": "c0", "true": 0, "maps": {m: _heat(k) for k, m in enumerate(MODEL_NAMES)},
               "preds": {m: 0 for m in MODEL_NAMES}}]
    plot_gradcam_grid(g_rows, tmp_path / "g.png", title="Grad-CAM — Benign Mass (tohum 42)")
    assert box["fig"]._suptitle.get_text() == "Grad-CAM — Benign Mass (tohum 42)"
    box.clear()
    c_rows = [{"image": _img(0), "case_id": "c0", "true": 0, "maps": [0.4 + 0.2 * _heat(k) for k in range(4)]}]
    plot_cbam_maps(c_rows, tmp_path / "c.png", title="CBAM — Benign Mass (tohum 42)")
    assert box["fig"]._suptitle.get_text() == "CBAM — Benign Mass (tohum 42)"


def test_default_titles_name_the_seed_slot(tmp_path, monkeypatch):
    from src.viz_explain import cbam_title, gradcam_title
    assert gradcam_title(" (tohum 42)").startswith("Grad-CAM (tohum 42): ")
    assert cbam_title(" — Benign Mass (tohum 42)").startswith("DenseNet121 + CBAM uzamsal dikkat haritaları — Benign Mass (tohum 42)")
    assert gradcam_title().startswith("Grad-CAM: ")
