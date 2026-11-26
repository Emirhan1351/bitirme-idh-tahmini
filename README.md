# Gliomlarda IDH Mutasyonu Tahmini – Bitirme Projesi

**Ekip:** Elif Çağlayan, Emirhan Cengiz
**Danışman:** Doç. Dr. Emir Seyyedabbasi

Beyin tümörlü hastaların MR görüntülerinden derin öğrenme ile **IDH mutasyonu var mı, yok mu** tahmini yapıyoruz.
Asıl soru: normal MR görüntülerine (T1, T1c, T2, FLAIR) özel MR görüntüleri (ADC, ASL, SWI, FA/MD) eklenince tahmin ne kadar iyileşiyor?

Veri seti: [UCSF-PDGM (TCIA)](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) – 501 çekim, 495 hasta.

> **Not:** MR verileri bu depoda **yok** (çok büyük, yaklaşık 9 GB). Kod GitHub'dan, veri ortak Drive klasöründen indirilir.

---

## Kurulum (bir kere yapılır)

### 1. Kodu indir
VS Code → `Cmd + Shift + P` → **Git: Clone** → bu deponun adresini yapıştır → bir klasör seç.
Ya da terminalde:
```
git clone <bu deponun adresi>
cd bitirme-idh-tahmini
```

### 2. Python ortamını kur
Python 3.11 kullanıyoruz (`python3 --version` ile kontrol et).
```
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```
Satır başında `(env)` görünmeli. Terminali her açtığında `source env/bin/activate` komutunu tekrar yaz.
VS Code'da: `Cmd + Shift + P` → **Python: Select Interpreter** → içinde `env` geçeni seç.

### 3. Veriyi indir
**Yol A – Ortak Drive (önerilen):**
1. Drive'daki `data` klasörünü indir: <DRIVE LİNKİ BURAYA>
2. Drive büyük klasörleri birkaç `.zip` parçası halinde indirir. Hepsini aç ve içlerindekileri **tek bir `data` klasöründe** birleştir.
3. `data` klasörünü projenin içine koy (aşağıdaki düzene bak).

**Yol B – TCIA'dan kendin indir:**
1. [IBM Aspera Client](https://www.ibm.com/aspera/connect) kur (*IBM Aspera Client (Replaces IBM Aspera Connect)*, macOS).
2. [TCIA sayfasında](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) **Data Access** tablosu → *Images and Annotations* satırı → **Download (142gb)**.
3. Açılan sayfada **"Download all"a basma!** `UCSF-PDGM-v5` klasörüne gir, istediğin hastaları işaretle, **Download**.
4. Aynı tablodaki *Clinical data* satırından `UCSF-PDGM-metadata_v5.csv` dosyasını indir (linke sağ tık → Bağlantılı Dosyayı İndir).
5. Hepsini `data` klasörüne koy.

> TCIA Data Retriever bu veri setiyle **çalışmaz**, Aspera gerekir.

### 4. Klasör düzeni
```
bitirme-idh-tahmini/
├── data/                          ← GitHub'a gitmez
│   ├── UCSF-PDGM-metadata_v5.csv  ← klinik tablo (yaş, IDH, derece)
│   └── UCSF-PDGM-v5/
│       ├── UCSF-PDGM-0004_nifti/  ← her klasör = 1 hasta
│       ├── UCSF-PDGM-0005_nifti/
│       └── ...
├── env/                           ← GitHub'a gitmez
├── hasta_goster.py
├── veri_kontrol.py
├── requirements.txt
└── README.md
```

---

## Kullanım

### Veriyi kontrol et
```
python veri_kontrol.py
```
`data` içindeki bütün hastaları bulur, CSV ile eşleştirir, eksik dosya var mı kontrol eder.
Sonucu `data/hasta_listesi.csv` olarak kaydeder.

### Bir hastayı görüntüle
```
python hasta_goster.py 4
```
Hasta numarasını yazman yeterli. Tümörün en geniş kesitinde T1c, FLAIR, ADC, ASL, SWI ve tümör maskesini yan yana gösterir.

---

## Bir hasta klasöründe ne var?

| Grup | Dosya eki | Kullanıyor muyuz? |
|---|---|---|
| Normal MR | `T1`, `T1c`, `T2`, `FLAIR` | Evet – temel model |
| Özel MR | `ADC`, `ASL`, `SWI` | Evet – asıl karşılaştırma |
| DTI haritaları | `DTI_eddy_FA`, `MD`, `L1` (=AD), `L2`, `L3` (RD = (L2+L3)/2) | Evet |
| Tümör maskesi | `tumor_segmentation` | Evet – en geniş kesiti bulmak için |
| Diğer | `_bias`, `DWI`, `DTI_eddy_noreg`, `brain_*` | Şimdilik hayır |

CSV'deki ID'ler 3 hanelidir (`UCSF-PDGM-004`), klasör adları 4 hanelidir (`UCSF-PDGM-0004_nifti`); kod bu farkı kendisi çözer.

---

## Notlar
- Hasta seçerken **dengeli seç**: hastaların çoğu IDH-wildtype (mutasyonsuz). İlk 30 hastanın sadece 2'si mutasyonlu çıktı. Mutasyonlu hastalar çoğunlukla derece 2–3.
- Değişikliklerini göndermek için: VS Code → Source Control → mesaj yaz → **Commit** → **Sync Changes**.
- Yeni paket kurarsan `pip freeze > requirements.txt` ile listeyi güncelle.

## Veri atfı
Calabrese E, et al. *The University of California San Francisco Preoperative Diffuse Glioma MRI Dataset.* Radiology: Artificial Intelligence. 2022;4(6):e220058.
Veri: https://doi.org/10.7937/tcia.bdgf-8v37 (CC BY 4.0)