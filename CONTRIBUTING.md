# Katkı kuralları (MYM405 — CBIS-DDSM dört sınıflı ROI sınıflandırma)

Bu kurallar depoya katkıda bulunan herkes için bağlayıcıdır. Tasarım ayrıntıları için:
- `docs/design/2026-12-09-mamografi-dort-sinif-design.md` (ana tasarım)
- `docs/design/2026-12-10-dogruluk-v2-design.md` (doğruluk v2 eki)

## Görev
- **Sınıflar:** 0 Benign Mass, 1 Malignant Mass, 2 Benign Calcification, 3 Malignant Calcification.
- **Modeller:** DenseNet121, EfficientNetB0 ve DenseNet121+CBAM. Hepsi ImageNet ağırlıklarıyla başlar; başka model kullanılmaz.
- **Ölçütler:** accuracy, sınıf bazında P/R/F1, macro F1 ve karmaşıklık matrisi.

## Bilimsel geçerlilik
1. **Bölme hasta bazlıdır ve tektir:** `data/splits.csv`. Bölme dosyası, manifest ve önbellek yalnızca kendi betikleriyle üretilir; elle düzenlenmez. Bunlar `scripts/make_split.py`, `scripts/build_manifest.py` ve `scripts/preprocess.py`'dir.
2. **Test seti hiçbir seçimde kullanılmaz.** Hiperparametre, checkpoint, TTA, topluluk ve "en iyi sistem" kararları yalnızca doğrulama setiyle verilir. Test seti yalnızca son değerlendirmede okunur.
3. **Raporlanan model her zaman `best.pt`'dir.** `last.pt` hiçbir sonuçta kullanılmaz.
4. **Proje yönergesinin sabitlediği değerler hiçbir config'te değişmez:**
   - Adam ve başlangıç lr değeri 1e-4;
   - batch 16 ya da 32;
   - 30–50 epoch ve early stopping;
   - cross-entropy kaybı;
   - sınıf ağırlıkları yalnızca eğitim kümesinden hesaplanır;
   - yalnızca dört artırma: yatay çevirme, döndürme, öteleme ve ölçek;
   - ana protokolde 224 px girdi.

   Bunların dışındaki deneyler ayrı klasörde ve "ekstra" etiketiyle raporlanır: `outputs/hires448/`, `outputs/leaky/`.
5. **Sızıntılı bölme deneyi** (`outputs/leaky/`) yalnızca açıklama amaçlıdır. Ana tabloya ve model seçimine girmez; her çıktıda "geçersiz" diye etiketlenir.
6. **Ölçülmemiş bir sonuç yazılmaz.** Doğrulanmış bulgu ile hipotez ayrı tutulur.

## Veri güvenliği
- Ham veri üçüncü taraf verisidir: `config.yaml` → `paths.raw_root`. Yalnızca projenin kendi betikleri okur.
- Ham verideki dosya yolları veri klasörünün dışına çıkamaz.
- `data/processed/` ve `outputs/runs/**/*.pt` git dışıdır.

## Kod
- **Yapılandırma:** her şey config üzerinden yürür. Model yalnızca `build_model_from_cfg(name, cfg, pretrained)` ile kurulur. Tohumlar sabittir. Koda yerel mutlak yol yazılmaz.
- **TDD:** önce başarısız test, sonra kod. Tip ipuçları kullanılır; fonksiyonlar küçük ve saf tutulur.
- **Testler:**
  ```bash
  .venv/bin/python -m pytest -q -W error::UserWarning
  ```
- **MPS:** model çalıştıran her komutta `PYTORCH_ENABLE_MPS_FALLBACK=1` gerekir. Aynı anda iki eğitim başlatılmaz (tek GPU).
- **Uzun koşular:** `bash scripts/run_v2_chain.sh` arka planda çalışır. Önce `--smoke` ile denenir. Zincir yeniden başlatılabilir; tamamlanan iş atlanır.

## Git
- **Commit öncesi kanca** (`.githooks/pre-commit`): klonladıktan sonra bir kez etkinleştirilir:
  ```bash
  git config core.hooksPath .githooks
  ```
  - Kod, config ya da test değişen her commit'te test takımı çalışır; testler kırmızıysa commit reddedilir.
  - Kanca `--no-verify` ile atlanmaz.
  - Kanca çalışma ağacını test eder. Bu yüzden dosyalar parça parça değil, bütün olarak stage edilir.
- **Commit mesajı:** Türkçe yazılır ve `feat:` / `fix:` / `docs:` / `chore:` ile başlar.
- **Dallar:** `main` incelenmiş sürümdür. Geliştirme ayrı dalda yapılır ve `main`'e incelemeden sonra birleştirilir.
