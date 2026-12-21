# NeuroConnectAI

**NeuroConnectAI**, **ABIDE I** (*Autism Brain Imaging Data Exchange*) veri seti üzerinde **C-PAC** ön işleme hattıyla çıkarılmış **CC200** ROI zaman serilerini kullanarak dinlenme durumu fMRI (rs-fMRI) fonksiyonel bağlantı sınıflandırması ve açıklanabilirlik analizi yapan, tekrarlanabilir bir araştırma hattıdır.

> **Ders Projesi:** Bu proje **BSM-440 Yapay Sinir Ağları** dersi kapsamında yapılmıştır.
>
> **Sorumluluk Reddi:** Yalnızca araştırma amaçlıdır. Üretilen skorlar kalibre edilmemiş araştırma skorlarıdır ve açıklanabilirlik çıktıları nedensel veya klinik tanı kanıtı niteliği taşımaz.

---

## Genel Bakış

NeuroConnectAI, 200 bölgeli Craddock parselasyonundan (`rois_cc200`) elde edilen fonksiyonel bağlantı matrisleriyle Otizm Spektrum Bozukluğu (ASD) ve Tipik Gelişen Kontrol (TDC) gruplarını ayırt etmede klasik makine öğrenmesi ve derin öğrenme modellerini karşılaştırır:

- **Ön İşleme ve Kalite Kontrol (QC):** `nilearn` üzerinden kalite kontrolünden geçmiş ABIDE I (`cpac`, bant-geçiş filtreli, global sinyal regresyonsuz) zaman serilerini indirir; geçersiz etiket, kimlik veya sinyal içeren örnekleri eler; simetrik Fisher-z bağlantı matrisleri ($200 \times 200$, üst üçgende $19{,}900$ benzersiz bağlantı) üretir ve katmanlı (stratified) %70 / %15 / %15 eğitim / doğrulama / test ayrımı oluşturur (20 merkezden 856 kabul edilen, 15 elenen katılımcı).
- **Model Karşılaştırmaları:** `Dummy`, RBF `SVM`, `MLP`, `MLP_no_dropout` (ablasyon), `PCA_MLP` (128 PCA bileşeni) ve doğrudan $200 \times 200$ matris üzerinde çalışan 2B `CNN` modellerini eğitip karşılaştırır.
- **İstatistiksel Değerlendirme:** Test seti üzerinde bootstrap %95 ROC-AUC güven aralıkları, tek yönlü Mann-Whitney U $p$-değerleri ($H_1: \text{AUC} > 0.5$), ROC eğrileri, karmaşıklık (confusion) matrisleri ve eğitim/doğrulama kayıp grafiklerini üretir.
- **Merkezler Arası Genelleme (LOSO):** Uygun 18 ABIDE veri toplama merkezinin tamamında (seçici örnekleme olmadan) *Leave-One-Site-Out* (LOSO) SVM genelleme testi uygular.
- **Açıklanabilirlik ve Arayüz:** Eğitim seti grup fark haritası, doğrulama seti MLP `gradient × input` bağlantı önem sıralaması, dairesel konnektogram, isteğe bağlı 3B etkileşimli beyin görünümü ve **Streamlit** araştırma panosu sunar.

---

## Karşılaştırma Sonuçları (ABIDE I, C-PAC CC200)

Önceden hesaplanmış test seti metrikleri (`analysis/analysis.csv`, kabul edilen katılımcı sayısı $N = 856$):

| Model | ROC-AUC | %95 Güven Aralığı | Macro-F1 | Doğruluk (Accuracy) | Duyarlılık (Sensitivity) | Özgüllük (Specificity) | $p$ ($\text{AUC} > 0.5$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP** | **0.753** | [0.666, 0.834] | **0.705** | **0.705** | **0.717** | 0.696 | $3.97 \times 10^{-7}$ |
| **SVM** | 0.710 | [0.616, 0.799] | 0.669 | 0.674 | 0.583 | 0.754 | $2.06 \times 10^{-5}$ |
| **PCA_MLP** | 0.693 | [0.601, 0.782] | 0.661 | 0.667 | 0.583 | 0.739 | $8.30 \times 10^{-5}$ |
| **MLP_no_dropout** | 0.648 | [0.550, 0.740] | 0.581 | 0.597 | 0.433 | 0.739 | $1.97 \times 10^{-3}$ |
| **CNN** | 0.523 | [0.420, 0.623] | 0.348 | 0.535 | 0.000 | 1.000 | $0.324$ |
| **Dummy** | 0.500 | [0.500, 0.500] | 0.348 | 0.535 | 0.000 | 1.000 | $1.000$ |

Uygun 18 merkezde Leave-One-Site-Out (LOSO) SVM genelleme sonucu (`analysis/site_holdout_svm.csv`): ortalama AUC **0.719** (OHSU merkezinde `0.487` ile LEUVEN_2 merkezinde `0.859` arasında; NYU merkezinde $n = 170$ ile `0.810`).

---

## Gereksinimler ve Kurulum

Proje, doğrulanan **Python 3.11.9** sürümüne ve aşağıdaki kütüphane sürümlerine sabitlenmiştir (`tensorflow==2.21.0`, `scikit-learn==1.9.1`, `nilearn==0.14.1`, `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `matplotlib==3.11.2`, `joblib==1.6.0`, `streamlit==1.67.0`).

### Seçenek 1: `uv` ile Kurulum (Önerilen)

`uv`, `.python-version` dosyasına göre Python 3.11.9'u otomatik indirir ve `uv.lock` üzerinden birebir aynı sanal ortamı kurar:

```bash
uv sync
```

Komutları doğrudan `uv run` ile çalıştırabilirsiniz:

```bash
uv run streamlit run app.py
uv run neuroconnect --help
```

### Seçenek 2: `pip` ve `requirements.txt` ile Kurulum

Sisteminizde **Python 3.11** (önerilen `3.11.9`) yüklü olduğundan emin olun:

```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Kurulum sonrası komutları `python -m neuroconnect` veya `streamlit` üzerinden çalıştırabilirsiniz:

```bash
streamlit run app.py
python -m neuroconnect --help
```

---

## Kullanım

### Araştırma Panosunu (Dashboard) Başlatma

`analysis/` ve `visualizations/` klasörlerindeki önceden hesaplanmış tablo ve grafikler repoda bulunduğu için bağımlılıkları kurduktan hemen sonra arayüzü açabilirsiniz:

```bash
# uv ile
uv run streamlit run app.py

# Aktif sanal ortam (venv) ile
streamlit run app.py
```

### Veri ve Eğitim Hattını Uçtan Uca Çalıştırma

Tüm aşamalar tek bir komut satırı arayüzü (`uv run neuroconnect <komut>` veya `python -m neuroconnect <komut>`) üzerinden yönetilir:

```bash
# 1. ABIDE I C-PAC CC200 verisini indir (isteğe bağlı; `prepare` de otomatik indirir)
uv run neuroconnect download

# 2. Kalite kontrol, Fisher-z matrisleri ve katmanlı %70/%15/%15 ayrımı -> data/processed/
uv run neuroconnect prepare

# 3. Dummy, SVM, MLP, MLP_no_dropout, PCA_MLP ve CNN eğitimi -> data/results/ & saved_models/
uv run neuroconnect train

# 4. İstatistiksel analiz (bootstrap CI, p-değerleri, ROC, karmaşıklık ve kayıp grafikleri) -> analysis/
uv run neuroconnect evaluate

# 5. Leave-One-Site-Out (LOSO) SVM merkez genelleme testi -> analysis/site_holdout_svm.csv
uv run neuroconnect site-test

# 6. Grup fark haritası, MLP gradient × input açıklanabilirliği ve konnektogram -> visualizations/
uv run neuroconnect visualize

# Veya 2–6. aşamaların tamamını sırayla çalıştırın:
uv run neuroconnect run-all
```

> **İsteğe Bağlı 3B Anatomik Konnektom:** Bağımsız olarak doğrulanmış CC200 MNI koordinatlarını (`roi,x,y,z` sütunları ve `1..200` sıralı `roi` değerleriyle) `data/cc200_coordinates.csv` konumuna koyarsanız, `neuroconnect visualize` etkileşimli 3B beyin çıktısını `visualizations/brain.html` olarak da üretir.

### Birim Testlerini Çalıştırma

```bash
uv run python -m unittest discover -s tests -v
```

---

## Proje Yapısı

```text
NeuroConnectAI/
├── pyproject.toml           # Proje tanımı, sabitlenmiş bağımlılıklar ve CLI giriş noktası
├── uv.lock                  # uv için tekrarlanabilir kilit dosyası
├── requirements.txt         # pip install -r requirements.txt için sabitlenmiş bağımlılıklar
├── .python-version          # Sabitlenmiş Python 3.11.9 sürüm bilgisi
├── app.py                   # Streamlit araştırma panosu
├── neuroconnect/
│   ├── __init__.py
│   ├── __main__.py          # `python -m neuroconnect` çağrısını destekler
│   ├── cli.py               # Tüm aşamalar için birleşik CLI
│   ├── config.py            # Ortak dosya yolları ve sabitler
│   ├── features.py          # ROI kalite kontrolü ve Fisher-z üst üçgen öznitelik çıkarımı
│   ├── download.py          # ABIDE I C-PAC CC200 veri indirici (Nilearn)
│   ├── prepare.py           # QC filtreleme, Fisher-z dönüşümü, katmanlı veri ayrımı
│   ├── train.py             # Klasik ve Keras model eğitimi
│   ├── evaluate.py          # Bootstrap AUC CI, Mann-Whitney U p-değerleri, ROC/CM/kayıp grafikleri
│   ├── site_test.py         # Leave-One-Site-Out (LOSO) SVM merkez testi
│   └── visualize.py         # Grup farkı, gradient × input önem grafiği ve konnektogram
├── tests/
│   └── test_features.py     # Öznitelik çıkarımı ve CLI birim testleri
├── analysis/                # Önceden hesaplanmış metrik tabloları, ROC, karmaşıklık ve kayıp grafikleri
└── visualizations/          # Önceden hesaplanmış grup farkı, açıklanabilirlik ve konnektogram görselleri
```

---

## MLP İyileştirmesi: MLP ve MLP_v2 Karşılaştırması

Bu bölüm yalnızca MLP modelindeki iyileştirmeyi anlatır; diğer modeller ve sonuçlar değişmemiştir. Temel `MLP` karşılaştırma için korunmuş, yanına iyileştirilmiş sürüm `MLP_v2` eklenmiştir (`neuroconnect/mlp.py`).

### Ne değişti?

Temel MLP 19.900 bağlantının tamamını alıp yaklaşık 600 eğitim örneğine karşı yaklaşık 2,56 milyon ağırlık öğrenmeye çalışır; bu, aşırı öğrenmeye çok açıktır. `MLP_v2` aynı ileri beslemeli mimari ailesindendir, ancak daha küçük ve daha güçlü düzenlileştirilmiştir:

| | MLP (temel) | MLP_v2 (iyileştirilmiş) |
| :--- | :--- | :--- |
| Girdi | 19.900 bağlantının tamamı | Yalnızca eğitim setinde seçilen en ayırt edici 2000 bağlantı (t-testi) |
| Katmanlar | Dense 128 → 64 → 1 | Dense 64 → 32 → 1 |
| Parametre sayısı | ~2,56 milyon | ~130 bin |
| Düzenlileştirme | Dropout (0.5) | Dropout (0.5) + L2 + Batch Normalization + Gaussian girdi gürültüsü |
| Kayıp | Standart | Sınıf ağırlıklı |
| Eğitim | Sabit öğrenme hızı, val. kaybına göre erken durdurma | Öğrenme hızı azaltma, val. AUC'sine göre erken durdurma |
| Model sayısı | 1 | 5 farklı tohumla eğitilen modelin olasılık ortalaması |

Öznitelik seçimi, standardizasyon ve karar eşiği yalnızca eğitim (ve doğrulama) kişilerine fit edilir; test verisine sızıntı yoktur.

### Değerlendirme yöntemi

Sabit %15'lik test bölünmesi yalnızca 129 kişi içerdiğinden AUC farkları gürültülüdür (%95 güven aralığı yaklaşık ±0.08). Bu nedenle model karşılaştırması ayrıca 856 katılımcının tamamında **5 katlı çapraz doğrulamanın 3 kez tekrarı (15 kat)** ile yapılmıştır (`python -m neuroconnect cv`). Her katta ön işleme yalnızca o katın eğitim kişilerine fit edilir.

### Sonuçlar

| Değerlendirme | Model | ROC-AUC | Doğruluk | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: |
| Çapraz doğrulama (15 kat, ort. ± std) | MLP | 0.701 ± 0.039 | 0.641 | 0.631 |
| Çapraz doğrulama (15 kat, ort. ± std) | **MLP_v2** | **0.716 ± 0.041** | **0.651** | **0.645** |
| Sabit test bölünmesi (n = 129) | MLP | 0.729 | 0.628 | 0.625 |
| Sabit test bölünmesi (n = 129) | **MLP_v2** | **0.752** | **0.690** | **0.684** |

Eşik, doğrulama kümesinde Youden J ile seçilmiştir; AUC eşikten bağımsızdır.

### Yorum

`MLP_v2`, hem çapraz doğrulamada hem sabit bölünmede temel MLP'den sayısal olarak daha iyi sonuç vermiştir (çapraz doğrulamada AUC +0.015, doğruluk +0.010), ağ ~20 kat daha az parametreyle çalışmaktadır ve tek bir bölünmeye değil 15 kata dayanan bir değerlendirmeyle ölçülmüştür. Ancak çapraz doğrulamadaki AUC farkı istatistiksel olarak anlamlı değildir (düzeltilmiş eşleştirilmiş t-testi, $p = 0.51$); bu nedenle sonuç "MLP_v2 kanıtlanmış biçimde daha iyi" değil, "daha küçük ve daha düzenlileştirilmiş bir ağ, en az temel MLP kadar iyi ve sayısal olarak biraz daha iyi" şeklinde okunmalıdır. Sabit bölünmedeki daha büyük fark (0.752) şanslı bir bölünmenin etkisi olabilir. Merkez uyumlaştırma (`MLP_v2_site`) ve zaman serisi kesitleriyle veri artırma (`MLP_v2_site_aug`) denenmiş, çapraz doğrulamada anlamlı ek kazanç sağlamamıştır.

```bash
python -m neuroconnect train --skip-cnn   # MLP ve MLP_v2'yi (ve diğer modelleri) eğitir
python -m neuroconnect evaluate
python -m neuroconnect cv                 # tekrarlı çapraz doğrulama
```

---

## Kaynaklar ve Teşekkür

- Veri kaynağı: [ABIDE Preprocessed (Preprocessed Connectomes Project)](http://preprocessed-connectomes-project.github.io/abide/), [Nilearn](https://nilearn.github.io/) aracılığıyla indirilmektedir.
- Orijinal depo: [yarendeniztezcan/NeuroConnectAI](https://github.com/yarendeniztezcan/NeuroConnectAI).
