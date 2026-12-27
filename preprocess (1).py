#!/usr/bin/env python3
"""
UCSF-PDGM ön işleme
-------------------
Her hasta için:
  1) tümör maskesinden en geniş axial kesiti bulur (+ komşu kesitler: -4, -2, 0, +2, +4)
  2) tümörün etrafını kare olarak kırpar ve 128x128'e getirir
  3) her sekansı 0-1 aralığına normalize eder
  4) tümör maskesiyle birlikte hasta başına tek bir .npz dosyası olarak kaydeder
Sonunda hasta listesini (hasta_listesi.csv) ve 5 katlı çapraz doğrulama bölmesini (folds.csv) yazar.

Kullanım (Colab):
  python preprocess.py --data_dir "/content/drive/MyDrive/<proje>/UCSF-PDGM-v5" \
                       --meta "/content/drive/MyDrive/<proje>/UCSF-PDGM-metadata_v5.csv" \
                       --out  "/content/drive/MyDrive/<proje>/islenmis"
Tekrar çalıştırırsan sadece yeni hastaları işler (zorla hepsini yeniden: --force).
"""
import argparse
import os
import re
import sys
import traceback

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy.ndimage import map_coordinates
from sklearn.model_selection import StratifiedKFold

# kanal adı -> dosya son eki (UCSF-PDGM-XXXX_<sonek>.nii.gz)
CHANNELS_BIAS = {
    "T1": "T1_bias", "T1c": "T1c_bias", "T2": "T2_bias", "FLAIR": "FLAIR_bias",
    "ADC": "ADC", "ASL": "ASL", "SWI": "SWI_bias",
    "FA": "DTI_eddy_FA", "MD": "DTI_eddy_MD",
}
CHANNELS_RAW = dict(CHANNELS_BIAS, T1="T1", T1c="T1c", T2="T2", FLAIR="FLAIR", SWI="SWI")
MASK_SUFFIX = "tumor_segmentation"
OFFSETS = [0, -4, -2, 2, 4]  # 0 = en geniş kesit (her zaman ilk sırada)
SIZE = 128
MARGIN = 8  # tümör kutusunun etrafına eklenen piksel


def load_vol(path, ref=None):
    img = nib.load(path)
    if ref is not None and (img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-3)):
        img = resample_from_to(img, (ref.shape, ref.affine), order=1)
    return np.asarray(img.dataobj, dtype=np.float32)


def normalize(vol):
    """Sıfır olmayan (beyin) voksellerin %1-%99 aralığını 0-1'e çeker, arka plan 0 kalır."""
    brain = vol != 0
    if brain.sum() < 100:
        return np.zeros_like(vol)
    p1, p99 = np.percentile(vol[brain], [1, 99])
    if p99 - p1 < 1e-6:
        return np.zeros_like(vol)
    out = np.clip((vol - p1) / (p99 - p1), 0, 1)
    out[~brain] = 0
    return out.astype(np.float32)


def resize_window(sl, r0, c0, side, order):
    """sl[r0:r0+side, c0:c0+side] bölgesini 128x128'e örnekler."""
    rr = np.linspace(r0, r0 + side - 1, SIZE)
    cc = np.linspace(c0, c0 + side - 1, SIZE)
    grid = np.meshgrid(rr, cc, indexing="ij")
    return map_coordinates(sl, grid, order=order, mode="constant", cval=0.0)


def process_patient(pdir, pid, channels):
    ref_img = nib.load(os.path.join(pdir, f"{pid}_{MASK_SUFFIX}.nii.gz"))
    mask = np.asarray(ref_img.dataobj) > 0
    area = mask.sum(axis=(0, 1))
    if area.max() == 0:
        raise ValueError("tümör maskesi boş")
    center = int(area.argmax())
    slices = [center + o for o in OFFSETS if 0 <= center + o < mask.shape[2] and area[center + o] > 0]
    used_offsets = [s - center for s in slices]

    # tüm seçili kesitlerdeki tümörün ortak sınır kutusu (aynı kırpma tüm kesitlerde)
    sub = mask[:, :, slices].any(axis=2)
    rows = np.where(sub.any(axis=1))[0]
    cols = np.where(sub.any(axis=0))[0]
    h = rows.max() - rows.min() + 1
    w = cols.max() - cols.min() + 1
    side = int(min(max(h, w) + 2 * MARGIN, min(mask.shape[0], mask.shape[1])))
    cy = (rows.max() + rows.min()) // 2
    cx = (cols.max() + cols.min()) // 2
    r0 = int(np.clip(cy - side // 2, 0, mask.shape[0] - side))
    c0 = int(np.clip(cx - side // 2, 0, mask.shape[1] - side))

    X = np.zeros((len(slices), len(channels), SIZE, SIZE), dtype=np.float32)
    for ci, (cname, suf) in enumerate(channels.items()):
        path = os.path.join(pdir, f"{pid}_{suf}.nii.gz")
        vol = normalize(load_vol(path, ref_img))
        for si, z in enumerate(slices):
            X[si, ci] = resize_window(vol[:, :, z], r0, c0, side, order=1)
    M = np.stack([resize_window(mask[:, :, z].astype(np.float32), r0, c0, side, order=0) for z in slices])
    info = dict(center_slice=center, n_slices=len(slices), tumor_area=int(area[center]), crop_side=side)
    return X, (M > 0.5).astype(np.uint8), used_offsets, info


def label_from_idh(v):
    if pd.isna(v):
        return None
    return 0 if str(v).strip().lower() == "wildtype" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="UCSF-PDGM-XXXX_nifti klasörlerinin olduğu klasör")
    ap.add_argument("--meta", required=True, help="UCSF-PDGM-metadata_v5.csv")
    ap.add_argument("--out", required=True, help="çıktı klasörü")
    ap.add_argument("--raw", action="store_true", help="bias düzeltmesiz (ham) T1/T1c/T2/FLAIR/SWI kullan")
    ap.add_argument("--force", action="store_true", help="işlenmiş hastaları da yeniden işle")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    channels = CHANNELS_RAW if args.raw else CHANNELS_BIAS
    os.makedirs(os.path.join(args.out, "patients"), exist_ok=True)

    meta = pd.read_csv(args.meta)
    meta["num"] = pd.to_numeric(meta["ID"].astype(str).str.extract(r"(\d+)\s*$")[0], errors="coerce")
    meta = meta.dropna(subset=["num"]).copy()
    meta["num"] = meta["num"].astype(int)
    meta = meta.drop_duplicates("num").set_index("num")

    folders = sorted(d for d in os.listdir(args.data_dir) if re.fullmatch(r"UCSF-PDGM-\d{4}_nifti", d))
    print(f"{len(folders)} hasta klasörü bulundu.")
    rows = []
    for d in folders:
        pid = d.replace("_nifti", "")
        num = int(pid.split("-")[-1])
        row = dict(id=pid, num=num, status="ok", neden="")
        if num not in meta.index:
            row.update(status="atlandi", neden="metadata'da yok")
            rows.append(row); print(f"  {pid}: metadata'da yok, atlandı"); continue
        m = meta.loc[num]
        y = label_from_idh(m["IDH"])
        row.update(idh=y, idh_ayrinti=m["IDH"], yas=m["Age at MRI"], cinsiyet=m["Sex"], derece=m["WHO CNS Grade"])
        if y is None:
            row.update(status="atlandi", neden="IDH bilgisi yok")
            rows.append(row); print(f"  {pid}: IDH yok, atlandı"); continue
        pdir = os.path.join(args.data_dir, d)
        eksik = [s for s in list(channels.values()) + [MASK_SUFFIX]
                 if not os.path.exists(os.path.join(pdir, f"{pid}_{s}.nii.gz"))]
        if eksik:
            row.update(status="atlandi", neden="eksik dosya: " + ",".join(eksik))
            rows.append(row); print(f"  {pid}: eksik dosya {eksik}, atlandı"); continue
        npz = os.path.join(args.out, "patients", f"{pid}.npz")
        try:
            if os.path.exists(npz) and not args.force:
                z = np.load(npz, allow_pickle=True)
                info = dict(center_slice=int(z["center_slice"]), n_slices=int(z["x"].shape[0]),
                            tumor_area=int(z["tumor_area"]), crop_side=int(z["crop_side"]))
                print(f"  {pid}: zaten işlenmiş")
            else:
                X, M, offs, info = process_patient(pdir, pid, channels)
                np.savez_compressed(npz, x=X.astype(np.float16), m=M, channels=np.array(list(channels)),
                                    offsets=np.array(offs), y=y, center_slice=info["center_slice"],
                                    tumor_area=info["tumor_area"], crop_side=info["crop_side"])
                print(f"  {pid}: tamam (IDH={y}, {info['n_slices']} kesit, en geniş kesit={info['center_slice']})")
            row.update(info)
        except Exception as e:  # bozuk dosya vb.
            row.update(status="hata", neden=f"{type(e).__name__}: {e}")
            print(f"  {pid}: HATA -> {e}")
            traceback.print_exc(limit=1)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "hasta_listesi.csv"), index=False)
    ok = df[df.status == "ok"].copy()
    print("\nÖZET")
    print(df.status.value_counts().to_string())
    if len(ok):
        print(f"Kullanılabilir hasta: {len(ok)} (mutasyonlu={int((ok.idh == 1).sum())}, normal={int((ok.idh == 0).sum())})")
        print("Mutasyonlu hastaların derece dağılımı:", ok[ok.idh == 1].derece.value_counts().to_dict())
    n_min = int(min((ok.idh == 1).sum(), (ok.idh == 0).sum())) if len(ok) else 0
    if n_min >= args.n_folds:
        skf = StratifiedKFold(args.n_folds, shuffle=True, random_state=args.seed)
        ok = ok.reset_index(drop=True)
        ok["fold"] = -1
        for k, (_, te) in enumerate(skf.split(ok, ok.idh)):
            ok.loc[te, "fold"] = k
        ok[["id", "idh", "fold", "yas", "derece"]].to_csv(os.path.join(args.out, "folds.csv"), index=False)
        print("\nKat dağılımı (kat: mutasyonlu/normal):")
        for k in range(args.n_folds):
            f = ok[ok.fold == k]
            print(f"  kat {k}: {int((f.idh == 1).sum())}/{int((f.idh == 0).sum())}")
        print("folds.csv yazıldı. (Hasta listesi değişirse kat dağılımı da değişir; eğitime başlamadan önce son kez çalıştırın.)")
    else:
        print(f"\nUYARI: en küçük sınıfta {n_min} hasta var, {args.n_folds} kat için yetersiz; folds.csv yazılmadı.")
        sys.exit(1)


if __name__ == "__main__":
    main()
