# Tasarım: CBIS-DDSM Mamografi Lezyonlarının Dört Sınıflı Sınıflandırılması

- **Tarih:** 2026-12-09
- **Kaynak şartname:** `Proje_V2.pdf` (7 sayfa, makine öğrenmesi dersi proje yönergesi)
- **Ders:** MYM405 Makine Öğrenmesi, 2026–2027 Güz
- **Sunum/savunma:** bugünden 36 gün sonra (≈ 14 Ocak 2027)
- **Durum:** Kullanıcı onayına sunuldu

---

## 1. Amaç ve neden

Kullanıcı bir üniversite makine öğrenmesi dersini geçmek için bu projeyi teslim edecek, sunacak ve sözlü olarak savunacak. Projenin ders notuna etkisi yüksek.

Projenin kendisi: CBIS-DDSM veri setindeki lezyon kırpıntılarını (ROI / cropped image) dört sınıfa ayıran üç transfer öğrenme modeli (DenseNet121, EfficientNetB0, DenseNet121 + CBAM) eğitmek, test setinde değerlendirmek ve karşılaştırmak. Odak sorusu: CBAM dikkat mekanizması DenseNet121'e katkı sağlıyor mu?

**Kullanıcının koyduğu temel ilke:** PDF'te istenen her madde eksiksiz karşılanacak. Ekstralar ancak bunların üstüne eklenir, hiçbir ekstra bir PDF maddesinin yerine geçmez veya onu değiştirmez.

**Başarı tanımı:**
1. Bölüm 5'teki karşılama matrisindeki her satır kanıtıyla birlikte karşılanmış olmalı.
2. Sonuçlar dürüst ve sızıntısız olmalı.
3. Kullanıcı her adımı savunmada kendi cümleleriyle anlatabilmeli.

### 1.1 Ders bağlamı (ders bilgi paketinden)
- **Dersin amacı:** Öğrencinin gerçek bir probleme uygun makine öğrenmesi yöntemini seçmesi ve bu yöntemi **hata ve karmaşıklık açısından analiz etmesi**. Bu yüzden hata analizi (Ekstra 2) ve karmaşıklık analizi (Ekstra 3) en yüksek öncelikli ekstralar.
- **Müfredatta karşılığı olan konular:**
  - 4. hafta: SVM, aşırı öğrenme (overfit) → öğrenme eğrileri ve erken durdurma tartışması.
  - 5. hafta: Topluluk (ensemble) yöntemleri → Ekstra 6, üç modelin topluluğu.
  - 7. hafta: Veri indirgeme → Ekstra 7, öğrenilen özelliklerin PCA/t-SNE ile görselleştirilmesi.
  - 11–12. haftalar: Yapay sinir ağları ve derin öğrenme.
  - 13. hafta: Python ve derin öğrenme arayüzleri. Müfredat belirli bir kütüphane adı vermiyor. Kullanıcının hatırladığı kadarıyla derste ağırlıklı olarak PyTorch işlendi, Keras'a yalnızca değinildi.
- **Program yeterlilikleri:** Etik değerleri gözetmek ile sonuçları yazılı ve sözlü aktarmak tam puanla yer alıyor. Bu yüzden raporda kısa bir "Etik ve sınırlılıklar" bölümü olacak ve sunuma özen gösterilecek.
- **Kaynak kitaplar:** Murphy (2012) ve Bishop (2006). Raporda temel kavramlar için bunlara da atıf yapılabilir.

## 2. Hedefler, hedef dışı olanlar, anti-hedefler

**Hedefler**
- PDF'in 1–11. bölümlerindeki tüm gereksinimler (bkz. Bölüm 5).
- Savunmaya uygun anlatım: numaralı, Türkçe açıklamalı, çıktıları kayıtlı notebook'lar.
- PDF'in sorularını kanıtla cevaplayan ekstralar (Bölüm 6.9).
- Teslim paketi: kod, ağırlıklar, grafikler, tablolar, Word rapor taslağı, PowerPoint sunum taslağı, savunma notları.

**Hedef dışı**
- Tam mamografide lezyon tespiti veya segmentasyonu.
- İkili (benign/malignant) sınıflandırma.
- DICOM (TCIA, ~160 GB) üzerinden çalışmak.
- PDF dışındaki mimariler ve geniş hiperparametre araması.
- PDF'te olmayan ön işlemeler (CLAHE, histogram eşitleme vb.). Bunlar girdi tanımını değiştirir.
- Klinik kullanım iddiası.

**Anti-hedefler** (teknik olarak çalışsa bile başarısızlık sayılır)
- Hasta sızıntısı: aynı hastanın farklı kümelerde olması.
- Test setinin model seçimi, erken durdurma veya ayar için kullanılması.
- Kırpılmış görüntü yerine ROI maskeleri üzerinde eğitim (Kaggle sürümündeki bilinen tuzak).
- PDF'teki herhangi bir maddenin atlanması veya "benzeriyle" geçiştirilmesi.
- İyi sonuç veren tohumun seçilip gösterilmesi (cherry-picking).
- Kullanıcının açıklayamayacağı, gereksiz karmaşık kod.

## 3. Kısıtlar

- **Donanım:** Apple M4 Pro (16 çekirdek GPU), 24 GB RAM, ~86 GB boş disk. Eğitim yerelde PyTorch MPS ile yapılacak, CPU'ya düşme seçeneği de olacak.
- **Veri:** Kaggle "CBIS-DDSM Breast Cancer Image Dataset" (awsaf49), JPEG sürümü, ~6 GB. İndirmeyi **kullanıcı kendi Kaggle hesabıyla yapar** (tarayıcıdan ya da kendi token'ıyla). Kimlik bilgisini biz girmeyiz.
- **Veri konumu:** Ham veri proje klasörünün dışında, yolu `config.yaml` içinde tanımlı. Proje içinde yalnızca küçük ara çıktılar tutulur (manifest, bölme dosyası, 224 piksellik önbellek).
- **Ortam:** `uv` ile projeye özel sanal ortam, sürümleri sabitlenmiş `requirements.txt`. Python sürümü builder'a bırakıldı (öneri 3.12, geniş paket uyumu için).
- **Taşınabilirlik:** Kod belirli bir cihaza bağlı değildir. Cihaz otomatik seçilir: önce CUDA, yoksa MPS, o da yoksa CPU. Böylece hoca kodu kendi makinesinde (ör. NVIDIA GPU'lu bir bilgisayarda veya Colab'da) da çalıştırabilir. *(Benim kararım.)*
- **Süre:** 36 gün. Kodun yanında rapor, sunum ve prova için de zaman ayrılmalı.
- **Dil:** Rapor, sunum, notebook açıklamaları ve kod yorumları Türkçe. Kod tanımlayıcıları (değişken/fonksiyon adları) İngilizce.

## 4. Yaklaşımlar

| | Yaklaşım | Artı | Eksi |
|---|---|---|---|
| A | Sade, PDF'in birebir uygulaması. Kırpıntılar 224'e sıkıştırılır, her model tek eğitim, CBAM yalnızca en sonda | En az kod, en hızlı | CBAM'in "özellik çıkarım katmanlarına" entegrasyonunu zayıf karşılar. Tek koşuda 1–2 puanlık fark şans olabilir, "fark anlamlı mı?" sorusu cevapsız kalır |
| **B (seçilen)** | **PDF'e tam sadık ve sağlam bir deney.** PDF parametreleri aynen kullanılır; en-boy korumalı boyutlandırma, eğitimden hesaplanan sınıf ağırlıkları, her dense bloktan sonra CBAM, 3 tohum, istatistiksel karşılaştırma, Grad-CAM eklenir | Her PDF maddesi karşılanır; her ekleme savunmada tek cümleyle gerekçelendirilir; CBAM sorusuna kanıtla cevap verilir | 9 eğitim koşusu (~5–9 saat), A'dan biraz daha fazla kod |
| C | Performans odaklı. 384–512 çözünürlük, tam mamografiden bağlamlı kendi kırpıntılarımız, güçlü artırma, model birleştirme | Muhtemelen birkaç puan daha yüksek doğruluk | PDF'in 224 ve "veri setindeki cropped image" önerisinden sapar; 3–4 kat süre; savunması zor |

**Seçim:** Kullanıcı "PDF'in her maddesi zorunlu, ekstralar üstüne" ilkesini koydu. B, PDF'i olduğu gibi koruyup eklemeleri yalnızca üstüne koyan tek yaklaşım. C, PDF'ten sapması nedeniyle elendi. A, CBAM entegrasyonunu zayıf karşıladığı ve karşılaştırma sorularına kanıt üretmediği için elendi.

## 5. PDF karşılama matrisi (zorunlu çekirdek)

Bu tablo projenin omurgası. Raporun ekine de "Gereksinim → Nerede karşılandı" tablosu olarak konacak. Kanıt sütunundaki notebook numaraları Bölüm 6.10'daki yapıya göredir.

| ID | PDF § | Gereksinim | Nasıl karşılanır | Kanıt |
|---|---|---|---|---|
| R1.1 | 1, 3 | CBIS-DDSM kullanımı | Kaggle JPEG sürümü (PDF'te alternatif erişim olarak verilen kaynak) | NB01, rapor §3 |
| R1.2 | 1, 5 | Transfer öğrenme ile 3 model | ImageNet ağırlıklı DenseNet121, EfficientNetB0, DenseNet121+CBAM | `src/models`, NB03 |
| R1.3 | 1, 9 | Hangi mimarinin daha başarılı olduğu | Karşılaştırma tablosu + 5 sorunun cevabı | NB04, rapor §9 |
| R2.1 | 2 | 4 sınıf, sabit numaralar: 0 Benign Mass, 1 Malignant Mass, 2 Benign Calcification, 3 Malignant Calcification | Etiket sözlüğü tek yerde tanımlı, test ile doğrulanır | `src/data/labels.py`, test |
| R2.2 | 2 | Model girdi görüntüsünü 4 sınıftan birine atar | Çıkış katmanı 4 nöron + softmax | `src/models`, test |
| R3.1 | 3 | Görüntü dosyaları, CSV'ler ve etiketler incelenir | Klasör yapısı, CSV sütunları, değer dağılımları, örnek görüntüler | NB01 |
| R3.2 | 3 | ROI/cropped görüntüler belirlenir | `dicom_info.csv` (SeriesDescription) + içerik kontrolü (maskeler ikili) | NB01, `manifest.py`, test |
| R3.3 | 3 | Görüntünün hangi vakaya ait olduğu kontrol edilir | Her satır için hasta kimliği, meme tarafı, görünüm ve anormallik no'su manifest'te; yol ile CSV kimliği çapraz kontrol edilir | NB01 |
| R3.4 | 3 | Görüntüler patolojiyle eşleştirilir | Manifest'te `pathology` → `label` | NB01 |
| R3.5–3.6 | 3 | 4 sınıfın görüntü sayıları + tablo | Sınıf × kaynak (mass/calc, resmi train/test) tablosu, BENIGN_WITHOUT_CALLBACK ayrıca gösterilir | NB01, rapor Tablo 1 |
| R3.7 | 3 | Mass ve Calc metadata dosyaları ayrı ele alınır, eşleşme doğru yapılır | Lezyon tipi kaynak CSV'den alınır, `abnormality type` sütunuyla çapraz kontrol edilir | `manifest.py`, test |
| R3.8 | 3 | Hasta ve vaka kimlikleri korunur | Manifest'te `patient_id` ve `case_id` sütunları; bölme dosyasında da tutulur | `manifest.csv`, `splits.csv` |
| R4.1 | 4.1 | Python + OpenCV/PIL ile okuma | OpenCV (`cv2.imread`, gri seviye) | `preprocess.py` |
| R4.2 | 4.2 | 224×224 boyutlandırma | Siyah kenar boşluğuyla kareye tamamlanır, sonra 224×224'e küçültülür | `preprocess.py`, NB02 |
| R4.3 | 4.3 | Önceden eğitilmiş ağırlıklara uygun normalizasyon | [0,1] aralığı, 3 kanala kopyalama, ImageNet ortalama/std | `dataset.py`, NB02 |
| R4.4 | 4.4 | Veri artırma: yatay çevirme, küçük açılı döndürme, kontrollü zoom, hafif öteleme; yalnızca eğitimde; klinik anlamı bozan dönüşüm yok | Yalnızca bu dört dönüşüm, yalnızca eğitim kümesinde | `dataset.py`, NB02 (örnek görseller) |
| R5.1 | 5.1 | DenseNet121: ImageNet ağırlıkları, sınıflandırma katmanı kaldırılır, 4 sınıflı yeni katman, transfer öğrenme | torchvision `densenet121(IMAGENET1K_V1)`, `classifier = Linear(1024, 4)` | `src/models` |
| R5.2 | 5.2 | EfficientNetB0: ImageNet ağırlıkları, son katman 4 sınıfa | torchvision `efficientnet_b0(IMAGENET1K_V1)`, `classifier[1] = Linear(1280, 4)` | `src/models` |
| R5.3 | 5.3 | DenseNet121 + CBAM: kanal + uzamsal dikkat, özellik çıkarım katmanlarına entegre, 4 sınıflı çıkış | CBAM (Woo vd., 2018) dört dense bloğun her birinin çıkışına eklenir | `src/models/cbam.py`, NB03 |
| R6.1 | 6 | Üç model aynı veri ve aynı bölmeyle eğitilir | Tek `splits.csv`, tüm koşular onu okur | `splits.csv`, eğitim günlükleri |
| R6.2 | 6 | 224, batch 16/32, epoch 30–50, Adam, LR 1e-4, categorical CE, 4 sınıf, softmax | Batch 32, en az 30 / en fazla 50 epoch, Adam 1e-4, CE (softmax + categorical CE ile eşdeğer) | `config.yaml`, NB03 |
| R6.3 | 6 | Train/val loss ve accuracy takibi | Her epoch'ta kaydedilir ve çizilir | `history.csv`, NB03 grafikleri |
| R6.4 | 6 | Early Stopping ve Model Checkpoint | val_loss izlenir; en iyi ağırlık `best.pt` olarak kaydedilir | `train.py`, NB03 |
| R7.1 | 7 | %70 / %15 / %15 | Görüntü sayısına göre hedef oranlar, tolerans ±2 puan | NB02 tablosu |
| R7.2 | 7 | Hasta bazında bölme | Hasta gruplu, katmanlı (stratified) bölme; çakışma testle sıfır olarak doğrulanır | `split.py`, test, NB02 |
| R7.3 | 7 | Sınıf dağılımı korunur | Kümeler arası sınıf oranı farkı ≤ 2 puan | NB02 tablosu |
| R7.4 | 7 | Dengesizlik raporlanır, önlem yalnızca eğitimde | Dengesizlik tablosu; sınıf ağırlıkları yalnızca eğitim kümesinden hesaplanır | NB02, rapor |
| R8.1 | 8 | Her model: accuracy, 4 sınıf için ayrı P/R/F1, confusion matrix | `classification_report` + sayı ve oran olarak CM | NB04 |
| R8.2 | 8 | Macro F1 karşılaştırması | Tabloda ve grafikte | NB04 |
| R9.1 | 9 | PDF'teki karşılaştırma tablosu (Accuracy, Macro P/R/F1, Eğitim süresi × 3 model) | PDF'teki satır/sütun düzeni birebir korunur | NB04, rapor Tablo |
| R9.2 | 9 | 5 sorunun cevabı | Numaralı başlıklarla, sayılara dayanarak | NB04, rapor §9 |
| R10 | 10 | 9 beklenen çıktı | R1–R9 ile karşılanır, ayrıca grafikli karşılaştırma ve CBAM tartışması | Rapor |
| R11 | 11 | Teslimler: .py/.ipynb, veri hazırlama kodu, 3 modelin kodu ve ağırlığı, eğitim grafikleri, CM'ler, karşılaştırma tablosu, PDF/Word rapor | Bölüm 6.11'deki teslim paketi | `teslim/` klasörü |

## 6. Tasarım

### 6.1 Veri edinme
- Kullanıcı Kaggle veri setini indirip proje dışındaki bir klasöre açar (ör. `~/Datasets/cbis-ddsm/`), yolu `config.yaml`'a yazılır.
- Beklenen içerik: `csv/` (`mass_case_description_{train,test}_set.csv`, `calc_case_description_{train,test}_set.csv`, `dicom_info.csv`, `meta.csv`) ve `jpeg/<UID>/…jpg`. Gerçek sütun adları ve klasör yapısı NB01'de doğrulanır. Tasarım, bu adların doğrulanacağını varsayar.

### 6.2 Metadata eşleştirme ve etiketleme (manifest)
- **Örnek birimi:** Case CSV'lerindeki her satır, yani bir görünümdeki (CC/MLO) bir anormallik, bir kırpılmış görüntüye karşılık gelir. Literatürde toplam ~3.568 satır bildiriliyor (1.696 mass + 1.872 calc). Gerçek sayı NB01'de hesaplanır.
- **Lezyon tipi** hangi CSV'den geldiğine göre belirlenir (mass_* veya calc_*) ve `abnormality type` sütunuyla çapraz kontrol edilir.
- **Patoloji:**
  - `MALIGNANT` → malignant.
  - `BENIGN` ve `BENIGN_WITHOUT_CALLBACK` → benign.
  - BWC sayısı sınıf tablosunda ayrı bir sütunda gösterilir ve raporda gerekçelendirilir: BWC, takip gerektirmeyen iyi huylu lezyon demektir.
- **Kırpılmış görüntünün bulunması:**
  1. CSV'deki `cropped image file path` ve `ROI mask file path` alanlarından seri UID'leri çıkarılır.
  2. Bu UID'ler `dicom_info.csv` ile JPEG yollarına çevrilir.
  3. Adaylar arasından `SeriesDescription == "cropped images"` olan seçilir.
  4. **Son kontrol içerik üzerinden yapılır:** neredeyse tamamı iki gri değerden (0/255) oluşan görüntü maske sayılır ve elenir.
  5. NB01'de rastgele 48 kırpıntıdan bir görsel kontrol ızgarası gösterilir.
- **Manifest sütunları:** `case_id`, `patient_id`, `breast_side`, `view`, `abnormality_id`, `lesion_type`, `pathology_raw`, `label`, `label_name`, `source_csv`, `official_split`, `crop_path`, `image_h`, `image_w`. İsteğe bağlı olarak analiz için `assessment` ve `subtlety`.
- **Hatalı kayıtlar:**
  - Çözülemeyen kayıtlar dışlanır.
  - Aynı kırpıntıya düşen satırlar tekilleştirilir: etiketler aynıysa biri tutulur, çelişiyorsa ikisi de dışlanır.
  - Dışlanan her kayıt gerekçesiyle `exclusions.csv`'ye yazılır ve sayısı raporlanır.

### 6.3 Ön işleme
- **Okuma:** OpenCV ile gri seviye olarak okunur.
- **Kareye tamamlama ve boyutlandırma:** Görüntü uzun kenarına göre siyah (0) kenar boşluğuyla kareye tamamlanır, sonra `INTER_AREA` ile 224×224'e küçültülür. Sonuç PNG olarak `data/processed/224/` altına önbelleğe yazılır. Gerekçe: lezyon şekli ve kenar yapısı tanı için önemli, en-boy oranını bozmak bu bilgiyi çarpıtır.
- **Normalizasyon:** Tensör [0,1] aralığına alınır, 3 kanala kopyalanır, ImageNet ortalama/std (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225) uygulanır. Bu değerler iki torchvision ağırlığının da beklediği değerlerdir.
- **Veri artırma (yalnızca eğitimde):**
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomAffine(degrees=±10°, translate=(0.05, 0.05), scale=(0.9, 1.1), fill=0)`. Bu tek işlem döndürme, öteleme ve zoom'u birlikte yapar.
  - Başka dönüşüm yok: dikey çevirme, renk/kontrast oynaması, elastik bozulma, kesip çıkarma kullanılmaz.
  - Doğrulama ve test kümelerinde artırma uygulanmaz.

### 6.4 Hasta bazlı bölme
- Resmi CBIS-DDSM train/test ayrımı kullanılmaz, çünkü PDF 70/15/15 ve hasta bazlı bölme istiyor. Gerekçesi raporda yazılır, resmi ayrım bilgisi manifest'te yine de tutulur.
- **Gruplama:** `patient_id` (ör. `P_00001`). Aynı hastanın mass ve calc kayıtları dahil tüm görüntüleri tek kümeye gider.
- **Katmanlama:** 4 sınıflı etikete göre.
- **Yöntem:** Önce testi, sonra doğrulamayı ayıran iki aşamalı gruplu-katmanlı bölme (ör. `StratifiedGroupKFold`) ya da tohumlu aday bölmeler arasından kriterlere en iyi uyanı seçmek. Seçim builder'a bırakıldı.
- **Kabul kriterleri:**
  - Hasta çakışması 0 (assert ve test ile doğrulanır).
  - Küme büyüklükleri hedefin ±2 puan içinde.
  - Her kümede her sınıfın payı, genel paya göre ±2 puan içinde.
- **Sabitlik:** Bölme sabit bir tohumla bir kez üretilir ve `splits.csv` olarak kaydedilir. Bütün koşular yalnızca bu dosyayı okur.

### 6.5 Modeller
- **DenseNet121:** `torchvision.models.densenet121(weights=IMAGENET1K_V1)`. Orijinal `classifier` (1000 sınıf) atılır, yerine `Linear(1024, 4)` konur.
- **EfficientNetB0:** `torchvision.models.efficientnet_b0(weights=IMAGENET1K_V1)`. Mimarinin kendi `Dropout(0.2)`'si korunur, yalnızca son `Linear(1280, 1000)` katmanı `Linear(1280, 4)` ile değiştirilir (PDF: "son sınıflandırma katmanı değiştirilecek").
- **DenseNet121 + CBAM:**
  - DenseNet121 ile aynı omurga ve aynı kafa.
  - Standart CBAM, yani Woo vd. 2018'deki yapı:
    - **Kanal dikkati:** global ortalama ve maksimum havuzlama → paylaşılan MLP (azaltma oranı r = 16) → toplam → sigmoid.
    - **Uzamsal dikkat:** kanal ekseninde ortalama ve maksimum → 7×7 evrişim → sigmoid.
    - Sıra: önce kanal, sonra uzamsal dikkat, ikisi de çarpımsal uygulanır.
  - **Yerleşim:** `features` içinde `denseblock1..4`'ün her birinin hemen ardından (kanal sayıları 256, 512, 1024, 1024), yani geçiş katmanlarından ve `norm5`'ten önce.
  - Toplam ek parametre ~0,3 M (omurga ~7 M).
  - CBAM ağırlıkları rastgele başlatılır, geri kalan her şey DenseNet121 ile aynıdır. Böylece fark yalnızca CBAM'den gelir (kontrollü karşılaştırma).
- **Softmax:**
  - Modeller ham skor (logit) üretir, eğitimde `nn.CrossEntropyLoss` kullanılır. Bu, softmax + categorical cross-entropy ile matematiksel olarak aynıdır (log-softmax + NLL).
  - Tahmin ve değerlendirmede softmax açıkça uygulanır, olasılıklar kaydedilir.
  - Bu eşdeğerlik NB03'te ve savunma notlarında açıklanır.
- **Transfer öğrenme biçimi:** ImageNet ağırlıklarından başlayıp tüm katmanlar LR 1e-4 ile ince ayar edilir (dondurma yok). Gerekçe: ImageNet ile mamografi arasındaki alan farkı büyük.

### 6.6 Eğitim protokolü (üç model için birebir aynı)

| Parametre | Değer | PDF ile ilişkisi |
|---|---|---|
| Görüntü boyutu | 224×224 | aynı |
| Batch | 32 (bellek yetmezse 16) | aynı |
| Optimizer | Adam, lr = 1e-4, varsayılan beta'lar, weight decay yok | aynı |
| Kayıp | Sınıf ağırlıklı CE (softmax + categorical CE ile eşdeğer) | aynı fonksiyon. Ağırlıklar PDF §7'deki "önlem yalnızca eğitimde" maddesinin uygulaması |
| Sınıf ağırlığı | w_c = N / (K · n_c), yalnızca eğitim kümesinden | PDF §7 |
| Epoch | En az 30, en fazla 50 | PDF'teki 30–50 aralığı literal olarak korunur |
| Early Stopping | val_loss izlenir, sabır 10 epoch, yalnızca 30. epoch'tan sonra durdurabilir | PDF §6 |
| Model Checkpoint | En düşük val_loss'taki ağırlık `best.pt`, son epoch `last.pt` | PDF §6 |
| Değerlendirmede kullanılan ağırlık | `best.pt` | — |
| Cihaz | MPS (CPU'ya düşme seçeneğiyle), float32 | — |

- **Her epoch'ta kaydedilenler:** train_loss, val_loss, train_acc, val_acc (PDF), ayrıca val_macro_f1, epoch süresi ve öğrenme oranı. Hepsi `history.csv`'ye yazılır.
- **Eğitim süresi:** Koşu başına duvar saati süresi (eğitim + doğrulama) ve epoch başına ortalama süre `train_time.json`'a yazılır. Donanım da kaydedilir.
- **Tohumlar:**
  - 42, 43, 44. Bölme sabit, tohumlar yalnızca başlatmayı, veri sırasını ve artırmayı etkiler.
  - **Ana koşu tohum 42'dir:** PDF tabloları, confusion matrix'ler ve teslim edilen ağırlıklar bu koşudan gelir. Tohum seçimi sonuçlara bakılmadan önceden sabitlenir (cherry-picking yok).
  - Diğer iki tohum ekstra sağlamlık tablosunu besler.
- **Tekrarlanabilirlik:** Her koşu kendi config'ini, paket sürümlerini ve tohumunu kaydeder. MPS'in tam deterministik olmadığı raporda not edilir.
- **Test seti:** Bütün eğitimler bitip hiçbir şey değişmeyecek hale geldikten sonra **bir kez** değerlendirilir.

### 6.7 Değerlendirme (her model için, ana koşu)
- Genel accuracy.
- Dört sınıf için ayrı precision, recall ve F1.
- Macro P/R/F1 (ek olarak weighted).
- Confusion matrix: sayılarla ve satır normalize edilmiş haliyle, iki ayrı görsel.
- Eğitim ve doğrulama kayıp/doğruluk eğrileri: model başına ve üç model üst üste.
- Karşılaştırma grafikleri: macro metrikler için çubuk grafik, sınıf başına F1 için gruplu çubuk grafik.
- Tahminler ve olasılıklar `predictions/<run>.csv` olarak kaydedilir. Bütün sonradan analizler bu dosyalardan yapılır, modeller yeniden çalıştırılmaz.

### 6.8 Karşılaştırma (PDF §9)
- PDF'teki tablonun satır ve sütun düzeni birebir korunur: Accuracy, Macro Precision, Macro Recall, Macro F1-Score, Eğitim süresi × DenseNet121, EfficientNetB0, DenseNet121 + CBAM. Ana koşu değerleri yazılır.
- Hemen altında ekstra tablo yer alır: 3 tohumun ortalama ± standart sapması.
- PDF'teki 5 soru NB04'te ve raporda numaralı başlıklarla, sayılara dayanarak cevaplanır.

### 6.9 Ekstralar (öncelik sırasıyla, hepsi çekirdeğin üstüne)
1. **3 tohum sağlamlık tablosu:** Ortalama ± sapma ve her tohumun ayrı değerleri. CBAM farkının şans olup olmadığına cevap verir (Soru 3).
2. **Hata analizi** (dersin amacı):
   - Hiyerarşik hata analizi: 4×4 confusion matrix'ten iki ayrı başarı oranı türetilir, lezyon tipi (mass/calc) doğruluğu ve patoloji (benign/malignant) doğruluğu. Soru 4'ü güçlü cevaplar ("hatalar tür karışıklığından mı, iyi/kötü huylu karışıklığından mı?").
   - Model çiftleri arasında McNemar testi (özellikle DenseNet121 ve DenseNet121+CBAM).
   - Test setinde 1000 tekrarlı bootstrap ile accuracy ve macro F1 için %95 güven aralığı.
3. **Karmaşıklık analizi** (dersin amacı): Parametre sayısı, ağırlık dosyası boyutu, görüntü başına çıkarım süresi, eğitim süresi ve epoch başına süre. PDF §5.2'deki "EfficientNetB0 daha az parametreyle" iddiası sınanır.
4. **Görsel açıklanabilirlik:**
   - Aynı test görüntülerinde üç modelin Grad-CAM haritaları yan yana: her sınıftan doğru ve yanlış örnekler.
   - DenseNet121+CBAM'in kendi uzamsal dikkat haritaları doğrudan modülden alınarak gösterilir.
5. **ROC eğrileri:** Sınıf başına bire-karşı-hepsi AUC ve macro AUC.
6. **Topluluk (müfredat 5. hafta):** Üç ana modelin softmax olasılıklarının ortalaması (soft voting). Sonucu PDF tablosuna girmez, ayrı bir "ek deney" satırında raporlanır.
7. **Özellik uzayı görselleştirme (müfredat 7. hafta):** Her modelin son katman öncesi özellikleri, test setinde PCA ve t-SNE ile 2 boyuta indirgenir. Sınıfların ne kadar ayrıştığı ve CBAM'in ayrışmayı değiştirip değiştirmediği gösterilir.
8. **Hata galerisi:** Yanlış sınıflandırılan örnekler.
9. **Rapor ekleri:**
   - PDF karşılama tablosu (Bölüm 5'in sadeleştirilmiş hali).
   - "Etik ve sınırlılıklar" bölümü: anonim kamu verisi, klinik kullanım iddiası olmaması, veri setinin sınırlılıkları.
10. **Belgeler:**
   - Türkçe Word rapor taslağı.
   - 12–15 slaytlık PowerPoint sunum taslağı.
   - Savunma notları: muhtemel hoca soruları ve kısa cevaplar.
   - README: kurulum ve çalıştırma adımları.

**Yalnızca zaman kalırsa** (ana sonuçlar çıktıktan sonra kullanıcıyla kararlaştırılır):
- CBAM yerleşim ablasyonu: yalnızca son blok mu, her blok mu?
- Sunumda canlı demo için basit bir arayüz.

### 6.10 Proje yapısı (taslak, builder netleştirebilir)
```
mamografi-4sinif/
├── README.md, requirements.txt, config.yaml
├── src/
│   ├── data/      labels.py, manifest.py, split.py, preprocess.py, dataset.py
│   ├── models/    factory.py, cbam.py
│   ├── train.py   eğitim döngüsü, early stopping, checkpoint, zaman ölçümü
│   ├── evaluate.py metrikler, CM, tablolar, grafikler
│   ├── stats.py   McNemar, bootstrap
│   └── explain.py Grad-CAM, CBAM dikkat haritaları
├── scripts/       build_manifest, make_split, preprocess, train (CLI), run_all, evaluate_all
├── notebooks/
│   ├── 01_veri_inceleme.ipynb        R1.1, R3.x
│   ├── 02_onisleme_ve_bolme.ipynb    R4.x, R7.x
│   ├── 03_modeller_ve_egitim.ipynb   R5.x, R6.x
│   ├── 04_degerlendirme_ve_karsilastirma.ipynb  R8.x, R9.x, ekstralar 1–3, 5, 6
│   └── 05_aciklanabilirlik.ipynb     ekstralar 4, 7, 8
├── tests/
├── data/          manifest.csv, splits.csv, exclusions.csv, processed/224/   (ham veri dışarıda)
├── outputs/       runs/<model>_seed<k>/{best.pt,last.pt,history.csv,train_time.json,config.json}
│                  figures/, tables/, predictions/
└── docs/          rapor/, sunum/, savunma_notlari.md, design/
```
- **Notebook üslubu:** Her bölüm "[PDF §x]" etiketiyle başlar. Her kod hücresinden önce Türkçe "Ne yapıyoruz / Neden" açıklaması gelir. Notebook'lar çalıştırılmış ve çıktıları kayıtlı olarak teslim edilir.
- **Uzun eğitimler** notebook'tan değil, betikten (`scripts/train`, `run_all`) arka planda çalıştırılır. NB03 eğitim kurulumunu açıklar, eğitim komutunu gösterir ve kaydedilen geçmişlerden grafikleri çizer.

### 6.11 Teslim paketi (PDF §11)
- Python kaynak kodları: `src/`, `scripts/`, `notebooks/`.
- Veri hazırlama ve sınıflandırma kodları: manifest, bölme, ön işleme, NB01–NB02.
- Üç modelin kodu (`src/models`) ve ağırlıkları: ana koşunun `best.pt` dosyaları. Diğer tohumların ağırlıkları da isteğe bağlı eklenebilir.
- Eğitim/doğrulama başarı ve kayıp grafikleri (PNG).
- Her model için confusion matrix (PNG).
- Karşılaştırma tablosu (CSV + rapordaki tablo).
- Word rapor. Kullanıcı isterse PDF'e de dönüştürülür.
- **Paketleme (benim kararım):**
  - Ham veri (~6 GB) pakete konmaz. Pakette `manifest.csv`, `splits.csv` ve README'de verinin nasıl indirileceğini anlatan adımlar bulunur.
  - Teslim edilen ağırlıklar yalnızca ana koşunun üç `best.pt` dosyasıdır (toplam ~75–80 MB). Diğer tohumların ağırlıkları yerelde saklanır, istenirse pakete eklenir.

### 6.12 Doğrulama ve test stratejisi
- **Birim testleri (pytest):**
  - Etiket eşlemesi: 4 sınıf, BWC dahil.
  - Maske tespiti.
  - Manifest bütünlüğü: dosyalar mevcut, kırpıntı yolları tekil, her satırın etiketi var.
  - Bölme: hasta çakışması 0, oranlar ve sınıf payları tolerans içinde.
  - Ön işleme çıktısı: boyut ve veri tipi.
  - CBAM şekli korur.
  - Üç modelin çıktısı (B, 4), softmax toplamı 1.
  - Early stopping davranışı: sentetik kayıp dizisiyle, en az 30 epoch kuralı dahil.
  - Metrik fonksiyonları: oyuncak veride sklearn ile tutarlı.
- **Duman testi:** Her model 64 görüntüyle 2 epoch eğitilir, kayıp düşmeli ve dosyalar yazılmalı.
- **Son kontrol:** Bölüm 5'teki matrisin her satırının kanıtı tek tek işaretlenir.

## 7. Zaman çizelgesi (36 gün, sunum ≈ 14 Ocak 2027)

| Tarih | İş |
|---|---|
| 9–13 Ara | Ortam kurulumu; kullanıcının veriyi indirmesi; NB01; manifest; sınıf tablosu |
| 14–18 Ara | Ön işleme, bölme, model ve CBAM kodu, testler, duman eğitimi |
| 19–23 Ara | 9 eğitim koşusu (geceleri); NB03 grafikleri |
| 24–30 Ara | Değerlendirme, karşılaştırma, 5 soru, ekstralar (hata ve karmaşıklık analizi, Grad-CAM, ROC, topluluk, PCA/t-SNE) |
| 31 Ara – 6 Oca | Rapor taslağı, slaytlar, savunma notları |
| **7 Oca** | **Bütün teslimler hazır.** Kod/rapor teslimi sunumdan önceyse bile risk kalmaz *(benim kararım)* |
| 7–14 Oca | Kullanıcının incelemesi, düzeltmeler, sunum provası, tampon |

## 8. Kararlar: kimin kararı

**Kullanıcının kararları**
- PDF'in her maddesi zorunlu, ekstralar yalnızca üstüne eklenir.
- Değerlendirmede sunum ve sözlü savunma var, buna uygun anlatım gerekli.
- Süre 36 gün.
- B yaklaşımı.
- PyTorch: Kullanıcı derste ağırlıklı olarak PyTorch işlendiğini hatırlıyor. Müfredat (13. hafta, "Python ve derin öğrenme arayüzleri") Keras'ı zorunlu kılmıyor.

**Benim kararlarım** (kullanıcı düzeltebilir)
- Kaggle JPEG sürümü.
- BWC → benign.
- Resmi ayrım yerine 70/15/15 hasta bazlı bölme.
- Kareye siyah boşlukla tamamlama.
- Eğitimden hesaplanan sınıf ağırlıklı CE.
- CBAM her dense bloktan sonra, r = 16, 7×7.
- Tüm katmanların ince ayarı.
- Batch 32; en az 30, en fazla 50 epoch; val_loss üzerinde sabır 10.
- Tohumlar 42/43/44, ana koşu 42.
- Artırma parametreleri: ±10°, %5 öteleme, 0,9–1,1 zoom.
- Word rapor ve PowerPoint sunum.
- Notebook + `src/` yapısı.
- Türkçe anlatım, İngilizce tanımlayıcılar.
- Cihazdan bağımsız kod (CUDA → MPS → CPU).
- Teslim paketi ham veri olmadan; ağırlıklar yalnızca ana koşudan.
- Müfredata bağlanan ekstralar: topluluk (5. hafta) ve PCA/t-SNE (7. hafta). Hata ve karmaşıklık analizi önceliklendirildi (dersin amacı).
- Bütün teslimler 7 Ocak'ta hazır olacak.

**Açık konular** (kodu etkilemez, rapor aşamasından önce, en geç 30 Aralık'a kadar netleşmeli)
- Kod ve rapor teslim tarihi ile biçimi, sunum süresi, rapor şablonu veya sayfa sınırı. Varsayılan: 12–15 slayt, şablonsuz Word rapor.

## 9. Builder'a bırakılanlar
- Python sürümü ve tam paket sürümleri.
- Bölme algoritmasının ayrıntısı (Bölüm 6.4'teki kabul kriterleri sağlandığı sürece).
- Grad-CAM için kütüphane mi kendi kodumuz mu.
- DataLoader işçi sayısı.
- Grafik stilleri.
- Dosya ve fonksiyon adlarının ayrıntısı.
- Rapor ve slayt şablonunun görsel tasarımı.

## 10. Riskler

| Risk | Önlem |
|---|---|
| Kaggle'da kırpıntı ve maske yollarının karışması | SeriesDescription + içerik kontrolü + görsel ızgara + test |
| Doğruluğun düşük çıkması (literatürde ~%60–75) | Beklenti baştan raporda belirtilir; not yöntemden gelir; sonuçlar dürüstçe raporlanır |
| MPS'te desteklenmeyen işlem veya sayısal sorun | `PYTORCH_ENABLE_MPS_FALLBACK=1`, CPU yedeği, duman testi |
| Küçük veri ve tam ince ayar nedeniyle hızlı aşırı öğrenme | Artırma, early stopping ve checkpoint; eğrilerde açıkça tartışılır |
| Model farklarının gürültü düzeyinde kalması | 3 tohum, McNemar, bootstrap güven aralıkları |
| Disk (~12 GB: zip + açılmış hali) | 86 GB boş alan yeterli |
