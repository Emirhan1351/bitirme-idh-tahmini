# Colab hücresi: yaşı 58 ve altında olan hastalarda alt grup AUC analizi (Çizelge 7)
# P: proje klasörünün yolu (önceki hücrede tanımlıdır)
import pandas as pd, numpy as np, glob
from sklearn.metrics import roc_auc_score
META = P + "/UCSF-PDGM-metadata_v5 (1).csv"
SONUC = P + "/islenmis/sonuclar"
M = pd.read_csv(META)
M["num"] = pd.to_numeric(M["ID"].astype(str).str.extract(r"(\d+)\s*$")[0], errors="coerce")
M = M.dropna(subset=["num"]).drop_duplicates("num")
M["num"] = M["num"].astype(int)
yas_tablo = M.set_index("num")["Age at MRI"]
satirlar = []
for f in sorted(glob.glob(SONUC + "/*_oof.csv")):
    ad = f.split("/")[-1].replace("_oof.csv", "")
    d = pd.read_csv(f).groupby(["id", "y"]).p.mean().reset_index()
    d["yas"] = d["id"].str.extract(r"(\d+)$")[0].astype(int).map(yas_tablo)
    k = d[d.yas <= 58]
    satirlar.append((ad, len(k), int(k.y.sum()), round(roc_auc_score(k.y, k.p), 3), round(roc_auc_score(k.y, -k.yas), 3)))
print(pd.DataFrame(satirlar, columns=["deney", "hasta", "mutasyonlu", "AUC_model", "AUC_sadece_yas"]).to_string(index=False))
