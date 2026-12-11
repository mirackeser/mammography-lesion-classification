# Tasarım eki: Doğruluk iyileştirme (v2) ve yüksek çözünürlük deneyi

- **Tarih:** 2026-12-10
- **Ana tasarım:** `2026-12-09-mamografi-dort-sinif-design.md`. Bu ek, o dokümanın PDF gereksinimlerini (R1–R11) değiştirmez.
- **Seçilen yaklaşım:** B. Kullanıcı 2026-12-10'da seçti.

## 1. Amaç ve neden

İlk eğitim protokolü (v1) testte %61,8–65,0 doğruluk verdi. Kullanıcı için doğruluk öncelikli: amaç olabildiğince yüksek doğruluk veren, iyi eğitilmiş modeller. Proje 3–4 gün içinde nihai seviyeye gelecek.

**v1'in zayıf noktası** (yalnızca doğrulama verisiyle görülen):
- Doğrulama kaybı en düşük değerine 2.–6. epoch'ta iniyor. Sonra modeller ezberliyor: eğitim doğruluğu %97'ye çıkarken doğrulama kaybı ikiye katlanıyor.
- Checkpoint doğrulama kaybına göre seçildiği için model erken bir noktada kalıyor.
- v1 geçmişlerinde, macro F1'e göre seçilen epoch, kayba göre seçilene kıyasla doğrulamada ortalama +2,0 puan F1 ve +2,5 puan doğruluk veriyor. Bu değer iyimser, çünkü epoch'lar arasındaki en yüksek değer alınıyor.

## 2. Hedefler, hedef olmayanlar, kaçınılacaklar

**Hedefler:**
1. PDF'in sabitlediği ayarlar içinde, doğrulama setinde en iyi eğitim protokolünü (v2) bulmak.
2. Üç modeli v2 ile yeniden eğitmek: 3 model × 3 tohum. PDF tablosu bunlardan doldurulur.
3. Ekstra olarak 448 px deneyi yapmak ve "çözünürlük doğruluğu ne kadar sınırlıyor?" sorusunu cevaplamak.

**Hedef değil:**
- Mimari değiştirmek. PDF'teki üç model aynen kalır.
- PDF'in sabitlediği bir değeri ana tabloda değiştirmek.

**Kaçınılacaklar:**
- Test setine bakarak herhangi bir seçim yapmak.
- Sızıntı yaratan herhangi bir değişiklik: bölme, veri artırma sırası, istatistikler.
- Sonuçların bir kısmını gizlemek. v1 ve v2 birlikte raporlanır.

## 3. Sabit kısıtlar (PDF, değişmez)

| Kısıt | Değer |
|---|---|
| Girdi boyutu (ana tablo) | 224×224 |
| Optimizasyon | Adam, başlangıç öğrenme oranı 1e-4 |
| Batch boyutu | 16 veya 32 |
| Epoch sayısı | 30–50 |
| Kayıp | Categorical cross-entropy, softmax |
| Veri artırma | Yalnızca 4 dönüşüm (yatay çevirme, küçük açılı döndürme, kontrollü zoom, hafif öteleme), yalnızca eğitimde |
| Eğitim denetimi | Early stopping ve model checkpoint |
| Bölme | Aynı hasta bazlı bölme (`data/splits.csv`) |
| Sınıf ağırlıkları | Eğitim kümesinden |

## 4. Yaklaşımlar (değerlendirilen)

- **A) Yalnızca PDF sınırları içinde ayar araması.** PDF tam karşılanır. Kazanç sınırlı olur; çözünürlük kaynaklı kayıp gösterilemez.
- **B) A'ya ek olarak 448 px ekstra deneyi.** Seçilen yaklaşım. Ana tablo A ile doldurulur. Çözünürlük etkisi ayrı bir ekstra bölümde ölçülür. Ek makine süresi yaklaşık 8 saattir ve gece çalışabilir.
- **C) Yalnızca topluluk (ensemble).** Yeniden eğitim gerekmez, ama modeller iyileşmez. Bu, A ve B'nin son adımı olarak yine yapılır.

## 5. v2 aday değişiklikleri (hepsi PDF ile uyumlu)

| Kod | Değişiklik | Gerekçe | PDF uyumu |
|---|---|---|---|
| M | Checkpoint ve early stopping doğrulama macro F1'i izler (en yüksek); sabır 10, en az 30 epoch | Kayıp, aşırı güvenden dolayı yükselirken doğruluk ve F1 düşmüyor | PDF izlenecek ölçütü belirtmiyor |
| S | ReduceLROnPlateau: 1e-4'ten başlar, izlenen ölçüt 3 epoch iyileşmezse ×0,5, en düşük 1e-6 | Ezberleme başlayınca daha küçük adımlarla ince ayar | Başlangıç LR 1e-4, optimizasyon Adam kalır |
| LS | Label smoothing 0,1 | Aşırı güveni azaltır | Kayıp yine cross-entropy |
| WD | Adam `weight_decay=1e-4` | Düzenlileştirme | Optimizasyon yine Adam |
| D | Sınıflandırıcıdan önce dropout 0,3, üç modelde eşit. EfficientNet'in kendi 0,2'si de 0,3 yapılır | Ezberlemeye karşı; deney koşulları eşit kalır | "4 sınıflı yeni katman" korunur |
| B16 | Batch 16 | Küçük batch'in düzenlileştirici etkisi | PDF 16 veya 32 diyor |
| AUG+ | Döndürme 15°, öteleme 0,08, zoom 0,85–1,15 | Daha güçlü ama hâlâ "küçük, kontrollü, hafif" | Aynı 4 dönüşüm |
| TTA | Değerlendirmede görüntü ve yatay ayna görüntüsünün olasılık ortalaması | Eğitim maliyeti yok | Değerlendirme yöntemi; açıkça belirtilir |

## 6. Arama yöntemi (yalnızca doğrulama seti)

**Koşullar:**
- Arama yalnızca DenseNet121 ve tohum 42 ile yapılır. Seçilen protokol üç modele aynen uygulanır, böylece karşılaştırma adil kalır.
- Her adımda tam eğitim yapılır (30–50 epoch). Ölçüt, doğrulama macro F1'dir.

**Açgözlü sıra:**
1. **R1 = M + S.** v2'nin tabanıdır.
2. **R2 = R1 + LS.**
3. **R3 = en iyisi + WD + D.**
4. **R4 = en iyisi + B16.**
5. **R5 = en iyisi + AUG+.**

**Kabul kuralı:**
- Bir adım, o ana kadarki en iyi doğrulama macro F1'ini en az 0,5 puan geçerse kabul edilir. Geçmezse önceki en iyi korunur.
- Bu kural, tek tohumdaki gürültüyü kovalamamak içindir.

**Doğrulama:**
- Son aday ile ikinci en iyi aday, tohum 43 ile bir kez daha eğitilir.
- İki tohumun ortalamasıyla seçim yapılır.

**TTA:** her adayın en iyi checkpoint'inde doğrulama setinde ölçülür. En az 0,5 puan kazandırıyorsa bütün modellere uygulanır.

**Kayıt ve otomasyon:**
- Bütün adımlar `outputs/search/` altına kaydedilir.
- Kabul kuralı bir betikte kodlanır, böylece arama gece insansız çalışabilir.

## 7. Son eğitimler ve değerlendirme

**Son eğitimler:**
- v2 protokolü ile 3 model × 3 tohum eğitilir.
- Çıktılar ana konumlara yazılır: `outputs/runs`, `predictions`, `tables`, `figures`.
- v1 çıktıları git geçmişi korunarak `outputs/v1/` altına taşınır. v1'in tabloları, Aşama 3 düzeltmeleri uygulanmış haliyle yeniden üretilir.

**Doğrulama tahminleri:** değerlendirme betiği test tahminlerine ek olarak doğrulama tahminlerini de yazar. "En iyi nihai sistem" (tek model veya topluluk) doğrulama setine göre seçilir.

**Test seti:** v2 için bir kez değerlendirilir.

**Raporda:**
- Arama adımlarının doğrulama sonuçlarını gösteren bir ablasyon tablosu.
- v1 ve v2 test sonuçlarının yan yana karşılaştırması.
- "v1 sonuçları görüldükten sonra yalnızca doğrulama verisiyle iyileştirildi" açıklaması.

## 8. Ekstra: 448 px deneyi

**Kurulum:**
- v2 protokolü aynen kullanılır, yalnızca girdi boyutu 448'dir.
- Önbellek `data/processed/448` altına aynı ön işleme ile kurulur.
- Bellek yetmezse batch 16 kullanılır. Bu, PDF aralığı içindedir ve raporda belirtilir.

**Kapsam:**
- Süre yetmezse yalnızca tohum 42.
- Yeterse 3 tohum; tahmini süre yaklaşık 8 saattir.
- Çıktılar `outputs/hires448/` altına yazılır.

**Raporlama:**
- Ayrı bir "Ekstra: çözünürlük etkisi" tablosu: 224 ile 448'in sınıf başına karşılaştırması, ayrıca 448 topluluğu.
- PDF tablosu 224 modelleriyle kalır.

## 9. Uygulama notları (kodda)

- **Konfigürasyon:** `config.yaml` v2 ana protokol olur. `configs/v1.yaml` ve `configs/hires448.yaml` eklenir. Bütün yeni ayarlar config'ten okunur ve her koşunun `config.json`'una girer.
- **`EarlyStopping`:** izlenen ölçüt ve yön (`min`/`max`) parametre olur. Mevcut v1 davranışı testle korunur.
- **Eğitim:** zamanlayıcı, label smoothing, weight decay ve dropout eklenir. Her biri test-önce yazılır.
- **Değerlendirme:** `predict` fonksiyonuna TTA seçeneği eklenir. Doğrulama tahminleri `predictions/val/` altına yazılır.
- **Betikler:** `scripts/search.py` açgözlü aramayı ve kabul kuralını uygular. `run_all.sh` config parametresi alır.

## 10. Takvim (3–4 gün)

| Zaman | İş |
|---|---|
| 10–11 Aralık gecesi | Kod değişiklikleri (test-önce), arama (~2–2,5 sa), son 9 eğitim (~3–4 sa), ardından 448 eğitimleri (~8 sa). Hepsi otomatik ve sıralı. |
| 11 Aralık | Paralel olarak Notebook 01–02 (eğitime bağlı değil). Eğitimler bitince değerlendirme ve kontrol. |
| 12 Aralık | Notebook 03–05 ve 5 sorunun cevabı, README, son inceleme |
| 13 Aralık | Word rapor ve PowerPoint |
| 14 Aralık | Savunma notları, teslim paketi, son kontrol |

**Riskler:**
- Makine gece kapanabilir. Önlem: şarj takılı, kapak açık, caffeinate. Ayrıca run_all yarım kalan koşulardan devam eder.
- Kazanç küçük kalabilir. Önlem: sonuç ne olursa olsun dürüstçe raporlanır; topluluk ve 448 ekstra olarak eklenir.

## 11. Uygulayıcıya bırakılanlar

Kodun yapısı ve test adları uygulayıcıya bırakılır. Sayısal değerler ve arama kuralı bu dokümandaki gibidir.

## 12. Ekstra: sızıntı karşılaştırma deneyi (kullanıcı 2026-12-11'de onayladı)

**Neden:**
- Hoca yaklaşık %95 doğruluk bekliyor.
- Bu veri setinde yüksek sayı bildiren çalışmaların bir kısmında hasta veya görüntü sızıntısı var.
- Bu deney, doğruluk farkının nereden geldiğini ölçerek gösterir. Asıl sonuçların yerine geçmez; yalnızca açıklama amaçlıdır.

**Kurulum:**
- **Bölme:** Aynı manifest kullanılır. Hasta kimliği yok sayılarak görüntü düzeyinde, sınıf katmanlı, rastgele %70/%15/%15 bölme yapılır (tohum 2026). Bu bölme `data/splits_leaky.csv` dosyasına yazılır.
- **Raporlanan sızıntı ölçüsü:** Eğitim ile test arasında ortak hasta sayısı ve ortak görüntü oranı.
- **Eğitim:** v2 protokolüyle (aramanın seçtiği config) tek koşu yapılır: DenseNet121, tohum 42. Yalnızca bölme dosyası farklıdır. Sınıf ağırlıkları sızıntılı eğitim kümesinden hesaplanır.
- **Değerlendirme:** Sızıntılı test kümesinde yapılır. Sonuç, aynı modelin doğru bölmedeki (v2, DenseNet121, tohum 42) test sonucuyla yan yana konur.
- **Çıktılar:** `outputs/leaky/` ve `outputs/leaky/tables/leakage_comparison.csv`. Sütunlar: Bölme, Ortak hasta, Accuracy, Macro F1.

**Kaçınılacaklar:**
- Bu sonuç ana tabloya, PDF tablosuna veya "en iyi model" seçimine hiçbir şekilde girmez.
- Başlıklarda ve tabloda "sızıntılı (geçersiz) bölme" diye açıkça etiketlenir.

## 13. İki aşamalı ince ayar ve topluluk seçenekleri (2026-12-11)

Kullanıcının önceki projesinden (beyin MRI) alınan iki fikir ve bunlara ek olarak tohum topluluğu. Üçü de PDF'in sabit ayarlarını değiştirmez ve yalnızca doğrulama setiyle seçilir.

**13.1 İki aşamalı ince ayar (arama adımı R6).**
- **Yeni ayar:** `train.freeze_backbone_epochs: K`. Varsayılanı 0'dır; bu durumda v1 davranışı aynen korunur.
- **İlk K epoch:**
  - ImageNet'ten gelen omurga parametreleri donuk kalır. Bunlar `features` altındaki parametrelerdir; CBAM modülleri hariçtir.
  - Donuk omurga eval modunda çalışır, böylece BatchNorm istatistikleri değişmez.
  - Yalnızca yeni katmanlar öğrenir: sınıflandırıcı ve CBAM.
- **K+1. epoch'tan itibaren** bütün ağ eğitilir.
- **Değişmeyenler:** optimizer baştan sona Adam ve lr 1e-4'tür (PDF). Epoch sayımı, early stopping ve checkpoint kuralları değişmez.
- **Arama adımı:** R6 = `{"train.freeze_backbone_epochs": 3}`, R5'ten sonra aynı açgözlü kabul kuralıyla (≥ 0,005) denenir. Değer 3, çünkü v1'de en iyi epoch'lar 2–6 aralığındaydı; ısınma bundan kısa olmalı.

**13.2 Topluluk adayları (eğitim gerektirmez).**
`selection_val.csv`'deki adaylar şunlar olur:
- üç tek model (ana tohum);
- **Topluluk (eşit):** mevcut soft voting;
- **Topluluk (doğrulama F1 ağırlıklı):** ağırlıklar, her modelin doğrulama macro F1'inin normalize edilmiş halidir;
- **Tohum topluluğu (3 model × 3 tohum, eşit):** dokuz koşunun olasılık ortalaması.

Seçim doğrulama macro F1'e göre yapılır. Her adayın test sonucu `ensemble.csv`'de raporlanır.

**Açıklama yükümlülüğü:** F1 ağırlıkları doğrulama setinden hesaplanır ve aynı sette karşılaştırılır. Bu, doğrulama skorunda küçük bir iyimserlik yaratır; raporda belirtilir. Test seti hiçbir seçimde kullanılmaz.
