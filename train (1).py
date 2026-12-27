#!/usr/bin/env python3
"""
5 katlı çapraz doğrulama ile IDH sınıflandırma (ResNet, önceden eğitilmiş ağırlıklarla ince ayar).

Deneyler (hepsi aynı katlar, aynı ayarlar):
  anat       : T1, T1c, T2, FLAIR
  anat+ADC   : + ADC
  anat+ASL   : + ASL
  anat+SWI   : + SWI
  anat+FAMD  : + FA, MD
  anat+all   : hepsi (9 kanal)

Kullanım (Colab):
  python train.py --data "/content/drive/MyDrive/<proje>/islenmis" --exp all
Tek deney:   --exp anat+ADC
Ağırlıklandırma (tümör dışı piksel ağırlığı 0.3): --weight 0.3
Hızlı deneme: --epochs 3 --seeds 0 --max_folds 1
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ANAT = ["T1", "T1c", "T2", "FLAIR"]
EXPS = {
    "anat": ANAT,
    "anat+ADC": ANAT + ["ADC"],
    "anat+ASL": ANAT + ["ASL"],
    "anat+SWI": ANAT + ["SWI"],
    "anat+FAMD": ANAT + ["FA", "MD"],
    "anat+all": ANAT + ["ADC", "ASL", "SWI", "FA", "MD"],
}


def load_data(data_dir, folds_csv):
    folds = pd.read_csv(folds_csv)
    pts = []
    for _, r in folds.iterrows():
        z = np.load(os.path.join(data_dir, "patients", f"{r['id']}.npz"), allow_pickle=True)
        pts.append(dict(id=r["id"], y=int(r["idh"]), fold=int(r["fold"]), x=z["x"].astype(np.float32),
                        m=z["m"].astype(np.float32), channels=list(z["channels"])))
    return pts


def build_arrays(pts, channel_names, weight):
    """Her kesit bir örnek. Dönüş: X (N,C,H,W), y (N,), pid (N,), fold (N,)"""
    X, y, pid, fold = [], [], [], []
    for i, p in enumerate(pts):
        idx = [p["channels"].index(c) for c in channel_names]
        x = p["x"][:, idx]  # (S,C,H,W)
        if weight != 1.0:  # tümör çevresi ağırlıklandırma: tümör dışı pikseller * weight
            w = p["m"][:, None] + weight * (1 - p["m"][:, None])
            x = x * w
        X.append(x)
        n = x.shape[0]
        y += [p["y"]] * n; pid += [i] * n; fold += [p["fold"]] * n
    return torch.from_numpy(np.concatenate(X)), np.array(y), np.array(pid), np.array(fold)


def make_model(arch, in_ch, pretrained):
    import torchvision.models as tvm
    ctor = getattr(tvm, arch)
    model = None
    if pretrained:
        try:
            model = ctor(weights="IMAGENET1K_V1")
        except Exception as e:
            print(f"!! Önceden eğitilmiş ağırlıklar indirilemedi ({e}); rastgele başlangıçla devam ediliyor.")
    if model is None:
        model = ctor(weights=None)
    old = model.conv1
    new = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
    with torch.no_grad():  # RGB ağırlıklarının ortalamasını tüm kanallara yay
        new.weight.copy_(old.weight.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1) * 3.0 / in_ch)
    model.conv1 = new
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 1))
    return model


def augment(x):
    """Sadece eğitimde: rastgele döndürme/kaydırma/ölçek/yatay çevirme + parlaklık-kontrast oynatma."""
    B = x.shape[0]
    dev = x.device
    ang = (torch.rand(B, device=dev) * 2 - 1) * math.radians(15)
    sc = 1 + (torch.rand(B, device=dev) * 2 - 1) * 0.1
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    tx = (torch.rand(B, device=dev) * 2 - 1) * 0.08
    ty = (torch.rand(B, device=dev) * 2 - 1) * 0.08
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)
    gain = 1 + (torch.rand(B, x.shape[1], 1, 1, device=dev) * 2 - 1) * 0.1
    bias = (torch.rand(B, x.shape[1], 1, 1, device=dev) * 2 - 1) * 0.05
    return (x * gain + bias).clamp(0, 1)


def prep(x):
    return (x - 0.3) / 0.3


def run_fold(X, y, fold_ids, k, args, dev, seed):
    torch.manual_seed(seed * 100 + k)
    np.random.seed(seed * 100 + k)
    tr = np.where(fold_ids != k)[0]
    te = np.where(fold_ids == k)[0]
    model = make_model(args.arch, X.shape[1], not args.no_pretrained).to(dev)
    n_pos, n_neg = int((y[tr] == 1).sum()), int((y[tr] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * math.ceil(len(tr) / args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    Xtr, ytr = X[tr].to(dev), torch.from_numpy(y[tr]).float().to(dev)
    losses = []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr), device=dev)
        tot = 0.0
        for i in range(0, len(tr), args.bs):
            b = perm[i:i + args.bs]
            if len(b) < 2:  # BatchNorm tek örnekle çalışmaz
                continue
            xb = prep(augment(Xtr[b]))
            loss = F.binary_cross_entropy_with_logits(model(xb).squeeze(1), ytr[b], pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(b)
        losses.append(tot / len(tr))
    # değerlendirme: eğitimin SON epoch'undaki model (test katına bakarak seçim yok)
    model.eval()
    with torch.no_grad():
        p = torch.cat([torch.sigmoid(model(prep(X[te][i:i + 64].to(dev))).squeeze(1)).cpu()
                       for i in range(0, len(te), 64)]).numpy()
    return te, p, losses


def run_experiment(name, channel_names, pts, args, dev):
    X, y, pid, fold_ids = build_arrays(pts, channel_names, args.weight)
    tag = "" if args.weight == 1.0 else f"_w{args.weight}"
    rows = []
    n_folds = int(fold_ids.max()) + 1
    for seed in args.seeds:
        for k in range(n_folds):
            if args.max_folds and k >= args.max_folds:
                break
            t0 = time.time()
            te, p, losses = run_fold(X, y, fold_ids, k, args, dev, seed)
            df = pd.DataFrame(dict(pid=pid[te], p=p))
            pat = df.groupby("pid").p.mean()  # hasta düzeyi: kesit olasılıklarının ortalaması
            ytrue = np.array([pts[i]["y"] for i in pat.index])
            auc = roc_auc_score(ytrue, pat.values) if len(set(ytrue)) == 2 else float("nan")
            print(f"[{name}{tag}] seed={seed} kat={k} hasta={len(pat)} AUC={auc:.3f} "
                  f"son kayıp={losses[-1]:.3f} ({time.time() - t0:.0f} sn)", flush=True)
            for i, pr in pat.items():
                rows.append(dict(exp=name + tag, seed=seed, fold=k, id=pts[i]["id"], y=pts[i]["y"], p=float(pr)))
    out = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{name}{tag}_oof.csv")
    out.to_csv(path, index=False)
    m = out.groupby(["id", "y"]).p.mean().reset_index()  # tohumlar üzerinden ortalama
    if m.y.nunique() == 2:
        print(f"==> {name}{tag}: tüm hastalar birleşik AUC = {roc_auc_score(m.y, m.p):.3f}  ({path})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="preprocess.py çıktı klasörü")
    ap.add_argument("--exp", default="all", help="anat | anat+ADC | anat+ASL | anat+SWI | anat+FAMD | anat+all | all")
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight", type=float, default=1.0, help="tümör dışı piksellerin ağırlığı (1.0 = yok)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max_folds", type=int, default=0, help="hızlı deneme için kat sayısını sınırla")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--out", default=None, help="sonuç klasörü (varsayılan: <data>/sonuclar)")
    args = ap.parse_args()
    args.out = args.out or os.path.join(args.data, "sonuclar")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", dev, "| GPU yoksa eğitim yavaş olur: Colab'da Çalışma zamanı > GPU seçin.")
    pts = load_data(args.data, os.path.join(args.data, "folds.csv"))
    print(f"{len(pts)} hasta yüklendi (mutasyonlu={sum(p['y'] for p in pts)}).")
    names = list(EXPS) if args.exp == "all" else [args.exp]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "ayarlar.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    for n in names:
        run_experiment(n, EXPS[n], pts, args, dev)


if __name__ == "__main__":
    main()
