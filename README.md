# Gliomlarda IDH Mutasyonu Tahmini – Bitirme Projesi

**Ekip:** Elif Çağlayan, Emirhan Cengiz
**Danışmanlar:** Prof. Dr. Esin Öztürk Işık (Boğaziçi Üniversitesi), Doç. Dr. Emir Seyyedabbasi (İstinye Üniversitesi)
**Rapor başlığı:** Gliomlarda IDH Mutasyonu Tahmininde İleri MR Sekanslarının Derin Öğrenme ile Katkısının İncelenmesi: UCSF-PDGM Veri Kümesi Üzerinde Bir Çalışma

Beyin tümörlü (glioma) hastaların MR görüntülerinden derin öğrenme ile **IDH mutasyonu var mı, yok mu** tahmini yapıyoruz.
Asıl soru: rutin MR sekanslarına (T1, T1c, T2, FLAIR) **ileri sekanslar** (ADC, ASL, SWI, FA/MD) eklenince tahmin ne kadar iyileşiyor?

> **Bu bir pilot araştırma çalışmasıdır.** Yalnızca 52 hasta (13 IDH mutasyonlu) kullanılmıştır. Kod ve model klinik tanı veya tedavi kararı için kullanılamaz.

**Veri kümesi:** [UCSF-PDGM (TCIA)](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/), 501 kayıt.
MR verileri bu depoda **yoktur** (çok büyük). Kod GitHub'dan, veri aşağıdaki yollardan biriyle indirilir.

## Ana sonuçlar (52 hasta, hasta düzeyinde AUC, 5 katlı çapraz doğrulama × 3 tohum)

| Girdi | AUC (%95 GA) | ΔAUC (anat'a göre) | p |
|---|---|---|---|
| anat (T1, T1c, T2, FLAIR) | 0,799 (0,637–0,931) | — | — |
| anat + ADC | 0,854 (0,690–0,972) | +0,055 | 0,141 |
| anat + ASL | 0,856 (0,740–0,947) | +0,057 | 0,316 |
| anat + SWI | 0,771 (0,584–0,927) | −0,028 | 0,427 |
| anat + FA/MD | 0,911 (0,819–0,978) | +0,112 | 0,054 |
| anat + hepsi (9 kanal) | 0,931 (0,854–0,984) | +0,132 | 0,055 |

Hiçbir ileri sekansın katkısı p < 0,05 düzeyinde anlamlı bulunmamıştır. FA/MD ve tüm sekansların birlikte kullanımı anlamlılık sınırında bir eğilim göstermiştir. Yalnızca hasta yaşına dayanan referansın AUC değeri 0,822'dir, yani hastaların yaşları sonuçları büyük ölçüde etkiliyor. Ayrıntılar için rapora bakınız.

## Depodaki dosyalar

| Dosya | Ne yapar? |
|---|---|
| `preprocess.py` | Ham MR dosyalarından (`.nii.gz`) tümörün en geniş kesitini ve komşu kesitleri seçer, tümör çevresini kırpıp 128×128 piksele getirir, yoğunlukları 0–1'e çeker ve hasta başına `.npz` dosyası kaydeder. Hasta listesini ve 5 katlı bölmeyi de üretir. |
| `train.py` | Ön eğitimli ResNet-18'i 5 katlı çapraz doğrulama ve 3 tohumla eğitir. Altı deneyi (anat, +ADC, +ASL, +SWI, +FA/MD, +hepsi) çalıştırır, tahminleri `*_oof.csv` olarak kaydeder. |
| `summarize.py` | Tahminlerden AUC, bootstrap %95 güven aralığı, ΔAUC ve p değerlerini hesaplar; sonuç tablosunu ve ROC grafiğini üretir. |
| `yas_alt_analiz.py` | Yaşı 58 ve altında olan 35 hastada alt grup AUC analizi (rapordaki Çizelge 7). Colab hücresi olarak çalıştırılmıştır. |
| `hasta_goster.py` | Bir hastanın kanallarını ve tümör maskesini yan yana gösterir. |
| `veri_kontrol.py` | Veri klasöründeki hastaları bulur, CSV ile eşleştirir, eksik dosyaları kontrol eder. |

## Çalıştırma sırası

Eğitimler **Google Colab**'da (NVIDIA T4 GPU) yapılmıştır. Bir kat-tohum eğitimi yaklaşık 7–10 saniye, altı deneyin tamamı yaklaşık 15 dakika sürer.

```bash
# 1) Ön işleme
python preprocess.py --data_dir "<veri>/UCSF-PDGM-v5" --meta "<veri>/UCSF-PDGM-metadata_v5.csv" --out "<çıktı>/islenmis"

# 2) Eğitim (altı deneyin hepsi)
python train.py --data "<çıktı>/islenmis" --exp all

# 3) Özet tablo ve ROC grafiği
python summarize.py --results "<çıktı>/islenmis/sonuclar"
```

Tek deney için `--exp anat+ADC` gibi bir değer verilebilir. Hızlı deneme için: `--epochs 3 --seeds 0 --max_folds 1`.

## Kurulum (bir kere yapılır)

### 1. Kodu indir
VS Code → Cmd + Shift + P → Git: Clone → bu deponun adresini yapıştır. Ya da terminalde:

```bash
git clone https://github.com/Emirhan1351/bitirme-idh-tahmini.git
cd bitirme-idh-tahmini
```

### 2. Python ortamını kur
Python 3.11 kullanıyoruz (`python3 --version` ile kontrol et).

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

Satır başında `(env)` görünmeli. Terminali her açtığında `source env/bin/activate` komutunu tekrar yaz. VS Code'da: Cmd + Shift + P → Python: Select Interpreter → içinde `env` geçeni seç.

### 3. Veriyi indir

**Yol A – Ortak Drive (ekip için):** `data` klasörünü <DRIVE LİNKİ> adresinden indir. Drive büyük klasörleri birkaç `.zip` parçası halinde indirir. Hepsini aç, içindekileri tek bir `data` klasöründe birleştir ve projenin içine koy.

**Yol B – TCIA'dan kendin indir:**
1. [IBM Aspera Client](https://www.ibm.com/aspera/connect) kur.
2. [TCIA sayfasında](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) Data Access tablosu → *Images and Annotations* satırı → Download.
3. Açılan sayfada **"Download all"a basma** (yaklaşık 142 GB). `UCSF-PDGM-v5` klasörüne gir, istediğin hastaları işaretle, Download.
4. Aynı tablodaki *Clinical data* satırından `UCSF-PDGM-metadata_v5.csv` dosyasını indir.
5. Hepsini `data` klasörüne koy.

TCIA Data Retriever bu veri kümesiyle çalışmaz, Aspera gerekir.

### 4. Klasör düzeni

```
bitirme-idh-tahmini/
├── data/                          ← GitHub'a gitmez
│   ├── UCSF-PDGM-metadata_v5.csv  ← klinik tablo (yaş, IDH, derece)
│   └── UCSF-PDGM-v5/
│       ├── UCSF-PDGM-0004_nifti/  ← her klasör = 1 hasta
│       └── ...
├── env/                           ← GitHub'a gitmez
├── preprocess.py
├── train.py
├── summarize.py
├── yas_alt_analiz.py
├── hasta_goster.py
├── veri_kontrol.py
├── requirements.txt
└── README.md
```

## Bir hasta klasöründe ne var?

| Grup | Dosya eki | Kullandık mı? |
|---|---|---|
| Rutin MR | `T1_bias`, `T1c_bias`, `T2_bias`, `FLAIR_bias` | Evet, temel model |
| İleri MR | `ADC`, `ASL`, `SWI_bias` | Evet, asıl karşılaştırma |
| DTI haritaları | `DTI_eddy_FA`, `DTI_eddy_MD` | Evet |
| Tümör maskesi | `tumor_segmentation` | Evet, en geniş kesiti bulmak ve kırpmak için |
| Diğer | `DWI`, `DTI_eddy_noreg`, `brain_*`, AD/RD | Hayır |

CSV'deki ID'ler 3 hanelidir (`UCSF-PDGM-004`), klasör adları 4 hanelidir (`UCSF-PDGM-0004_nifti`); kod bu farkı kendisi çözer.

## Bilinen sınırlılıklar
- 52 hastalık, rastgele seçilmemiş (kolayda) bir alt küme kullanıldı. Hastaların tamamı WHO derece 4.
- Bağımsız dış doğrulama kümesi yok.
- Hasta yaşı ile IDH durumu güçlü ilişkili. Yaş farkı tam kapatılamadı.
- Ön raporda planlanan tümör çevresi ağırlıklandırma, Grad-CAM, AD/RD haritaları ve hiperparametre ayarı yapılmadı.

## Notlar
- Hasta seçerken dengeli seç: hastaların çoğu IDH mutasyonsuz. İlk 30 hastanın yalnızca 2'si mutasyonlu çıktı.
- Değişikliklerini göndermek için: VS Code → Source Control → mesaj yaz → Commit → Sync Changes.
- Yeni paket kurarsan `pip freeze > requirements.txt` ile listeyi güncelle.

## Atıf ve lisans
Veri: Calabrese E, et al. *The University of California San Francisco Preoperative Diffuse Glioma MRI Dataset.* Radiology: Artificial Intelligence. 2022;4(6):e220058. https://doi.org/10.1148/ryai.220058
Veri kümesi: https://doi.org/10.7937/tcia.bdgf-8v37 (kullanım koşulları TCIA sayfasında belirtilmiştir).
