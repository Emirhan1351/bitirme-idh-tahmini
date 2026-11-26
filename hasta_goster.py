"""
Bir UCSF-PDGM hastasinin MR goruntulerini ekranda gosterir.

Kullanim (Terminal'de, sanal ortam acikken):
    python hasta_goster.py 4          <- hasta numarasi (bitirme/data icinde arar)
    python hasta_goster.py 0021
    python hasta_goster.py ~/Downloads/UCSF-PDGM-0004_nifti   <- ya da tam klasor yolu

Ne yapar:
  1. Klasordeki T1c, FLAIR, ADC, ASL, SWI ve tumor maskesi dosyalarini bulur.
  2. Tumorun en genis gorundugu kesiti (dilimi) secer.
  3. Hepsini yan yana cizer; son kutuda tumor maskesini FLAIR'in ustune koyar.
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

# Dosya adinin sonunda aranan ek -> ekranda yazacak isim
SEKANSLAR = [
    ("_T1c", "T1c (kontrastli T1)"),
    ("_FLAIR", "FLAIR"),
    ("_ADC", "ADC"),
    ("_ASL", "ASL"),
    ("_SWI", "SWI"),
]


def dosya_bul(klasor, ek):
    """Klasorde '<ek>.nii.gz' ile biten dosyayi bulur (bias vb. surumleri atlar)."""
    adaylar = sorted(glob.glob(os.path.join(klasor, f"*{ek}.nii*")))
    return adaylar[0] if adaylar else None


def yukle(yol):
    return np.asarray(nib.load(yol).dataobj, dtype=np.float32)


VERI_KLASORU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def klasoru_coz(arg):
    """Hasta numarasi verildiyse data klasorunde arar, yol verildiyse aynen kullanir."""
    if arg.isdigit():
        ad = f"UCSF-PDGM-{int(arg):04d}_nifti"
        bulunan = glob.glob(os.path.join(VERI_KLASORU, "**", ad), recursive=True)
        if not bulunan:
            print(f"{ad} klasoru {VERI_KLASORU} icinde bulunamadi.")
            sys.exit(1)
        return bulunan[0]
    return os.path.expanduser(arg)


def main():
    if len(sys.argv) < 2:
        print("Kullanim: python hasta_goster.py <hasta_numarasi veya klasor>")
        sys.exit(1)
    klasor = klasoru_coz(sys.argv[1])

    print("Klasordeki dosyalar:")
    for f in sorted(os.listdir(klasor)):
        print("  ", f)

    maske_yolu = dosya_bul(klasor, "_tumor_segmentation")
    if maske_yolu is None:
        print("Tumor maskesi bulunamadi; ortadaki kesit gosterilecek.")
        maske = None
    else:
        maske = yukle(maske_yolu)

    goruntuler = []
    for ek, isim in SEKANSLAR:
        yol = dosya_bul(klasor, ek)
        if yol is None:
            print(f"UYARI: {isim} dosyasi bulunamadi, atlaniyor.")
            continue
        goruntuler.append((isim, yukle(yol)))
    if not goruntuler:
        print("Hicbir goruntu bulunamadi. Klasor yolunu kontrol edin.")
        sys.exit(1)

    # Eksenel kesit = 3. eksen (z). Tumor alani en buyuk olan z'yi sec.
    if maske is not None and maske.sum() > 0:
        alanlar = (maske > 0).sum(axis=(0, 1))
        z = int(np.argmax(alanlar))
        print(f"Tumorun en genis kesiti: z = {z} ({alanlar[z]} piksel)")
    else:
        z = goruntuler[0][1].shape[2] // 2

    n = len(goruntuler) + (1 if maske is not None else 0)
    fig, eksenler = plt.subplots(1, n, figsize=(3.2 * n, 3.6))
    eksenler = np.atleast_1d(eksenler)

    for ax, (isim, vol) in zip(eksenler, goruntuler):
        kesit = np.rot90(vol[:, :, z])
        ust = np.percentile(kesit, 99) or 1  # asiri parlak noktalari kirp
        ax.imshow(kesit, cmap="gray", vmin=0, vmax=ust)
        ax.set_title(isim)
        ax.axis("off")

    if maske is not None:
        ax = eksenler[-1]
        flair = dict(goruntuler).get("FLAIR", goruntuler[0][1])
        alt = np.rot90(flair[:, :, z])
        ax.imshow(alt, cmap="gray", vmin=0, vmax=np.percentile(alt, 99) or 1)
        m = np.rot90(maske[:, :, z])
        ax.imshow(np.ma.masked_where(m == 0, m), cmap="autumn", alpha=0.5)
        ax.set_title("Tumor maskesi")
        ax.axis("off")

    fig.suptitle(os.path.basename(os.path.normpath(klasor)) + f"  |  kesit z={z}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()