"""
Indirilen tum UCSF-PDGM hastalarini otomatik bulur, CSV ile eslestirir
ve her hastada gereken dosyalar var mi diye kontrol eder.

Klasor duzeni (bitirme klasorunun icinde):
    bitirme/
        data/
            UCSF-PDGM-metadata_v5.csv
            UCSF-PDGM-0004_nifti/
            UCSF-PDGM-0005_nifti/
            ...            (alt klasorlerde olmalari da sorun degil)
        hasta_goster.py
        veri_kontrol.py

Kullanim (VS Code terminalinde, (env) aciktayken):
    python veri_kontrol.py

Cikti:
    - Ekranda ozet: kac hasta var, kaci mutasyonlu, eksik dosya var mi
    - data/hasta_listesi.csv: her hasta icin ID, klasor, IDH, yas, derece, eksikler
"""
import glob
import os
import re
import sys

import pandas as pd

VERI_KLASORU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Projede kullanacagimiz dosyalar (dosya adinin sonundaki ek)
GEREKEN = ["T1", "T1c", "T2", "FLAIR",            # normal MR
           "ADC", "ASL", "SWI",                    # ozel MR
           # DTI haritalari: FSL adlandirmasi -> AD = L1, RD = (L2 + L3) / 2
           "FA", "MD", "L1", "L2", "L3",
           "tumor_segmentation"]                   # tumor maskesi


def hasta_klasorlerini_bul(kok):
    """kok altindaki (alt klasorler dahil) tum UCSF-PDGM-*_nifti klasorlerini bulur."""
    yollar = glob.glob(os.path.join(kok, "**", "UCSF-PDGM-*_nifti"), recursive=True)
    return sorted(p for p in yollar if os.path.isdir(p))


def klasor_adindan_id(klasor_adi):
    """'UCSF-PDGM-0004_nifti' -> 'UCSF-PDGM-004' (CSV'deki yazim)."""
    ad = klasor_adi.replace("_nifti", "")
    m = re.match(r"UCSF-PDGM-(\d+)(.*)", ad)
    if not m:
        return ad
    return f"UCSF-PDGM-{int(m.group(1)):03d}{m.group(2)}"


def dosya_var_mi(klasor, ek):
    return len(glob.glob(os.path.join(klasor, f"*_{ek}.nii*"))) > 0


def main():
    kok = os.path.expanduser(sys.argv[1]) if len(sys.argv) > 1 else VERI_KLASORU
    if not os.path.isdir(kok):
        print(f"Veri klasoru bulunamadi: {kok}")
        print("bitirme klasorunun icinde 'data' adinda bir klasor acip hastalari oraya tasiyin.")
        sys.exit(1)

    csvler = glob.glob(os.path.join(kok, "**", "*metadata*.csv"), recursive=True)
    if not csvler:
        print("CSV bulunamadi. UCSF-PDGM-metadata_v5.csv dosyasini data klasorune koyun.")
        sys.exit(1)
    tablo = pd.read_csv(csvler[0])
    tablo["ID"] = tablo["ID"].astype(str).str.strip()
    tablo = tablo.set_index("ID")

    klasorler = hasta_klasorlerini_bul(kok)
    if not klasorler:
        print(f"{kok} icinde UCSF-PDGM-*_nifti klasoru bulunamadi.")
        sys.exit(1)

    satirlar = []
    for yol in klasorler:
        ad = os.path.basename(yol)
        hid = klasor_adindan_id(ad)
        if hid in tablo.index:
            bilgi = tablo.loc[hid]
            idh = str(bilgi.get("IDH", "?"))
            yas = bilgi.get("Age at MRI", "?")
            derece = bilgi.get("WHO CNS Grade", "?")
        else:
            idh, yas, derece = "CSV'de yok", "?", "?"
        eksik = [e for e in GEREKEN if not dosya_var_mi(yol, e)]
        satirlar.append({
            "ID": hid,
            "klasor": yol,
            "IDH": idh,
            "IDH_mutasyonlu": int(idh.startswith("mutated")),
            "yas": yas,
            "derece": derece,
            "eksik_dosyalar": ", ".join(eksik),
        })

    sonuc = pd.DataFrame(satirlar)
    cikti = os.path.join(kok, "hasta_listesi.csv")
    sonuc.to_csv(cikti, index=False)

    print(f"Bulunan hasta klasoru : {len(sonuc)}")
    print(f"IDH mutasyonlu        : {sonuc['IDH_mutasyonlu'].sum()}")
    print(f"IDH mutasyonsuz       : {(sonuc['IDH'] == 'wildtype').sum()}")
    diger = sonuc[(sonuc["IDH_mutasyonlu"] == 0) & (sonuc["IDH"] != "wildtype")]
    if len(diger):
        print(f"Diger/bilinmeyen IDH  : {len(diger)}  -> {', '.join(diger['ID'])}")
    eksikli = sonuc[sonuc["eksik_dosyalar"] != ""]
    if len(eksikli):
        print("\nEksik dosyasi olan hastalar:")
        for _, s in eksikli.iterrows():
            print(f"  {s['ID']}: {s['eksik_dosyalar']}")
    else:
        print("\nTum hastalarda gereken dosyalarin hepsi mevcut.")
    print(f"\nTablo kaydedildi: {cikti}")
    print("\n" + sonuc[["ID", "IDH", "yas", "derece"]].to_string(index=False))


if __name__ == "__main__":
    main()