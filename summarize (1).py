#!/usr/bin/env python3
"""
train.py'nin ürettiği *_oof.csv dosyalarından rapor tablosunu ve şekli üretir.

Her deney için (hasta düzeyinde, 5 katın tahminleri birleşik):
  AUC, %95 güven aralığı (hastalar üzerinde bootstrap), doğruluk, duyarlılık, özgüllük
Anatomik temel modele göre fark: ΔAUC, %95 aralığı, p (eşleşik bootstrap)

Kullanım:  python summarize.py --results "<islenmis>/sonuclar"
Çıktı:     ozet.csv, ozet.md (rapora yapıştırılacak tablo), roc.png
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ORDER = ["anat", "anat+ADC", "anat+ASL", "anat+SWI", "anat+FAMD", "anat+all"]
N_BOOT = 2000


def patient_table(df):
    """Tohumlar üzerinden ortalama -> hasta başına tek olasılık."""
    return df.groupby("id").agg(y=("y", "first"), p=("p", "mean"))


def boot_indices(y, rng, n=N_BOOT):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    # sınıfları ayrı ayrı yeniden örnekle (her örnekte iki sınıf da bulunsun)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--baseline", default="anat")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tabs = {}
    for f in glob.glob(os.path.join(args.results, "*_oof.csv")):
        df = pd.read_csv(f)
        tabs[df.exp.iloc[0]] = patient_table(df)
    names = sorted(tabs, key=lambda n: (ORDER.index(n.split("_w")[0]) if n.split("_w")[0] in ORDER else 99, n))
    if not names:
        raise SystemExit("sonuç dosyası bulunamadı (*_oof.csv)")
    ids = sorted(set.intersection(*[set(t.index) for t in tabs.values()]))
    tabs = {n: tabs[n].loc[ids] for n in names}
    y = tabs[names[0]].y.values.astype(int)
    rng = np.random.default_rng(args.seed)
    idx = boot_indices(y, rng)
    print(f"{len(ids)} hasta (mutasyonlu={int(y.sum())}, normal={int((1 - y).sum())})")

    base = args.baseline if args.baseline in tabs else names[0]
    rows, aucs_boot = [], {}
    for n in names:
        p = tabs[n].p.values
        auc = roc_auc_score(y, p)
        boots = np.array([roc_auc_score(y[i], p[i]) for i in idx])
        aucs_boot[n] = boots
        pred = (p >= 0.5).astype(int)
        tp, tn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
        row = dict(deney=n, AUC=auc, AUC_alt=np.percentile(boots, 2.5), AUC_ust=np.percentile(boots, 97.5),
                   dogruluk=(tp + tn) / len(y), duyarlilik=tp / max(y.sum(), 1), ozgullugu=tn / max((1 - y).sum(), 1))
        rows.append(row)
    res = pd.DataFrame(rows)
    for r in rows:
        n = r["deney"]
        if n == base:
            r.update(dAUC=np.nan, dAUC_alt=np.nan, dAUC_ust=np.nan, p=np.nan)
            continue
        d = aucs_boot[n] - aucs_boot[base]
        p_two = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        r.update(dAUC=roc_auc_score(y, tabs[n].p.values) - roc_auc_score(y, tabs[base].p.values),
                 dAUC_alt=np.percentile(d, 2.5), dAUC_ust=np.percentile(d, 97.5), p=p_two)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.results, "ozet.csv"), index=False)

    # rapora yapıştırılacak Markdown tablo
    md = ["| Deney | AUC (%95 GA) | Doğruluk | Duyarlılık | Özgüllük | ΔAUC (temel modele göre) | p |",
          "|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        d = "—" if pd.isna(r.dAUC) else f"{r.dAUC:+.3f} ({r.dAUC_alt:+.3f}; {r.dAUC_ust:+.3f})"
        pv = "—" if pd.isna(r.p) else f"{r.p:.3f}"
        md.append(f"| {r.deney} | {r.AUC:.3f} ({r.AUC_alt:.3f}–{r.AUC_ust:.3f}) | {r.dogruluk:.2f} | "
                  f"{r.duyarlilik:.2f} | {r.ozgullugu:.2f} | {d} | {pv} |")
    text = "\n".join(md)
    with open(os.path.join(args.results, "ozet.md"), "w") as f:
        f.write(f"n = {len(ids)} hasta (mutasyonlu {int(y.sum())}, normal {int((1 - y).sum())}); "
                f"bootstrap {N_BOOT} tekrar; eşik 0.5\n\n" + text + "\n")
    print(text)

    # şekil: ROC eğrileri + AUC çubukları
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for n in names:
        fpr, tpr, _ = roc_curve(y, tabs[n].p.values)
        ax[0].plot(fpr, tpr, label=f"{n} ({res.set_index('deney').loc[n, 'AUC']:.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="1 - Özgüllük", ylabel="Duyarlılık", title="ROC eğrileri (hasta düzeyi)")
    ax[0].legend(fontsize=8, loc="lower right")
    a = res.AUC.values
    err = np.vstack([a - res.AUC_alt.values, res.AUC_ust.values - a])
    ax[1].bar(range(len(names)), a, yerr=err, capsize=4, color="#4c78a8")
    ax[1].axhline(0.5, color="k", ls="--", lw=0.8)
    ax[1].set_xticks(range(len(names)))
    ax[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax[1].set(ylabel="AUC", ylim=(0, 1), title="AUC ve %95 güven aralığı")
    plt.tight_layout()
    plt.savefig(os.path.join(args.results, "roc.png"), dpi=200)
    print("\nYazıldı:", os.path.join(args.results, "ozet.md"), "ve roc.png")


if __name__ == "__main__":
    main()
