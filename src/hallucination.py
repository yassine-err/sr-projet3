"""Catalogue des cas où un modèle invente des structures.

Principe (par zones de 32x32 pixels HR, pas de 16) sur la luminance Y :
  HF(x)   = x - flou gaussien(x)           (hautes fréquences = détails)
  netteté = ||HF(SR)|| / ||HF(HR)||         (< 1 : image plus floue que la vérité)
  écart   = ||HF(SR) - HF(HR)||² / (||HF(SR)||² + ||HF(HR)||²)
            0 = détails identiques, ~1 = détails sans rapport avec la vérité, 2 = détails en opposition
  Une zone est une « invention » si le modèle y produit au moins autant de détails que la vérité
  (netteté >= 0,8) MAIS que ces détails ne correspondent pas (écart >= 0,8), sur une zone réellement
  texturée ou au contraire lisse où le modèle ajoute de la texture.
  Une zone où l'écart est grand mais la netteté faible est classée « perte de détail » (flou), pas invention.

On mesure aussi la cohérence avec l'entrée : ré-réduire SR en bicubique doit redonner LR.
Une invention cohérente avec LR est indétectable sans l'image de référence : c'est le cas dangereux.

Enfin, pour la diffusion, l'écart-type entre 4 tirages indique où le modèle « hésite » ;
on mesure sa corrélation (Spearman) avec l'erreur réelle.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

from .data import degrade, list_images, load_rgb, mod_crop
from .metrics import to_y
from .train import load_cfg

METHODS = ["bicubique", "edsr_l1", "gan", "diffusion"]
LABELS = {"bicubique": "Bicubique", "edsr_l1": "EDSR (L1)", "gan": "GAN", "diffusion": "Diffusion"}
P, S = 32, 16


def hf(y):
    return y - cv2.GaussianBlur(y, (0, 0), 1.5)


def patch_stats(sr_y, hr_y, lr_err):
    hs, hh = hf(sr_y), hf(hr_y)
    H, W = hr_y.shape
    out = []
    for y in range(8, H - P - 8 + 1, S):
        for x in range(8, W - P - 8 + 1, S):
            a, b = hs[y:y + P, x:x + P], hh[y:y + P, x:x + P]
            ea, eb = (a ** 2).sum(), (b ** 2).sum()
            ed = ((a - b) ** 2).sum()
            out.append(dict(y=y, x=x,
                            hf_hr=np.sqrt(eb / P ** 2), hf_sr=np.sqrt(ea / P ** 2),
                            sharp=np.sqrt(ea / (eb + 1e-6)), gap=ed / (ea + eb + 1e-6),
                            mae=np.abs(sr_y[y:y + P, x:x + P] - hr_y[y:y + P, x:x + P]).mean(),
                            lr_err=lr_err[y // 4:(y + P) // 4, x // 4:(x + P) // 4].mean()))
    return pd.DataFrame(out)


def classify(r):
    textured = r.hf_hr > 3.0       # écart-type des détails en niveaux de Y
    if r.hf_sr > 3.0 and r.sharp >= 0.8 and r.gap >= 0.8 and (textured or r.hf_sr > 2.5 * r.hf_hr):
        return "invention"
    if textured and r.sharp < 0.6:
        return "perte de détail"
    return "fidèle"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    R = Path(args.results); fig_dir = R / "figures" / "hallucinations"; fig_dir.mkdir(parents=True, exist_ok=True)
    scale = cfg["scale"]

    all_rows, corr_rows = [], []
    for set_name, folder in cfg["data"]["test_dirs"].items():
        for f in list_images(folder):
            hr = np.asarray(mod_crop(load_rgb(f), scale)); name = f.stem
            lr = np.asarray(degrade(Image.fromarray(hr), scale)).astype(np.float64)
            hr_y = to_y(hr)
            for m in METHODS:
                sr = np.asarray(load_rgb(R / "sr" / m / set_name / f"{name}.png"))
                re_lr = np.asarray(degrade(Image.fromarray(sr), scale)).astype(np.float64)
                lr_err = np.abs(to_y(re_lr.astype(np.uint8)) - to_y(lr.astype(np.uint8)))
                df = patch_stats(to_y(sr), hr_y, lr_err)
                df["set"], df["image"], df["method"] = set_name, name, m
                all_rows.append(df)
            # incertitude de la diffusion : écart-type entre les tirages
            samples = sorted((R / "diffusion_samples" / set_name).glob(f"{name}_s*.png"))
            if samples:
                ys = np.stack([to_y(np.asarray(load_rgb(s))) for s in samples])
                std = ys.std(0)
                err = np.abs(to_y(np.asarray(load_rgb(R / "sr" / "diffusion" / set_name / f"{name}.png"))) - hr_y)
                b = scale
                rho = spearmanr(std[b:-b, b:-b].ravel()[::7], err[b:-b, b:-b].ravel()[::7]).statistic
                corr_rows.append(dict(set=set_name, image=name, spearman_std_vs_error=rho,
                                      mean_std=float(std.mean())))
                np.save(R / "diffusion_samples" / set_name / f"{name}_std.npy", std.astype(np.float32))

    df = pd.concat(all_rows, ignore_index=True)
    df["categorie"] = df.apply(classify, axis=1)
    df.to_csv(R / "tables" / "hallucination_patches.csv", index=False)
    rate = (df.assign(inv=df.categorie == "invention", flou=df.categorie == "perte de détail")
              .groupby(["method"], sort=False)[["inv", "flou"]].mean().mul(100).round(2)
              .rename(columns={"inv": "% zones inventées", "flou": "% zones floues"}))
    rate["cohérence LR (erreur Y moy.)"] = df.groupby("method", sort=False).lr_err.mean().round(3)
    rate = rate.reindex(METHODS)
    rate.to_csv(R / "tables" / "hallucination_rates.csv")
    print(rate.to_string(), flush=True)
    if corr_rows:
        c = pd.DataFrame(corr_rows); c.to_csv(R / "tables" / "diffusion_uncertainty.csv", index=False)
        print("Spearman moyen (écart-type des tirages vs erreur réelle) :", round(c.spearman_std_vs_error.mean(), 3))

    # ---- catalogue : zones inventées les plus marquées, sans recouvrement, max 2 par image
    inv = df[(df.categorie == "invention") & (df.method != "bicubique")].copy()
    inv["score"] = inv.gap * np.minimum(inv.sharp, 2) * inv.mae
    inv = inv.sort_values("score", ascending=False)
    chosen, per_img = [], {}
    for _, r in inv.iterrows():
        key = (r.set, r.image)
        if per_img.get(key, 0) >= 2:
            continue
        if any(c.set == r.set and c.image == r.image and abs(c.x - r.x) < 2 * P and abs(c.y - r.y) < 2 * P for c in chosen):
            continue
        chosen.append(r); per_img[key] = per_img.get(key, 0) + 1
        if len(chosen) >= args.top:
            break
    cat = pd.DataFrame(chosen)
    cat.to_csv(R / "tables" / "hallucination_catalogue.csv", index=False)

    # figure du catalogue : une ligne par cas, zone agrandie x2 autour de la zone (64x64)
    stds = [np.load(p) for p in (R / "diffusion_samples").rglob("*_std.npy")]
    std_vmax = float(np.percentile(np.concatenate([x.ravel() for x in stds]), 99)) if stds else 1.0
    cols = ["HR (vérité)"] + [LABELS[m] for m in METHODS] + ["Incertitude diffusion"]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(2.1 * len(cols), 2.25 * len(chosen)))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(chosen):
        f = Path(cfg["data"]["test_dirs"][r.set]) / f"{r.image}.png"
        hr = np.asarray(mod_crop(load_rgb(f), scale))
        cy, cx = int(r.y) + P // 2, int(r.x) + P // 2
        y0 = int(np.clip(cy - 32, 0, hr.shape[0] - 64)); x0 = int(np.clip(cx - 32, 0, hr.shape[1] - 64))
        crops = [hr] + [np.asarray(load_rgb(R / "sr" / m / r.set / f"{r.image}.png")) for m in METHODS]
        std_p = R / "diffusion_samples" / r.set / f"{r.image}_std.npy"
        std = np.load(std_p) if std_p.exists() else np.zeros(hr.shape[:2])
        for j, im in enumerate(crops + [std]):
            ax = axes[i, j]
            c = im[y0:y0 + 64, x0:x0 + 64]
            ax.imshow(c, cmap="magma" if j == len(cols) - 1 else None, vmin=0 if j == len(cols) - 1 else None,
                      vmax=std_vmax if j == len(cols) - 1 else None, interpolation="nearest")
            if j == 1 + METHODS.index(r.method):
                for s in ax.spines.values():
                    s.set_edgecolor("red"); s.set_linewidth(3)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=9)
        axes[i, 0].set_ylabel(f"#{i + 1} {r.set}/{r.image}\n{LABELS[r.method]}", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "catalogue.png", dpi=110)
    plt.close()

    # cartes d'invention sur deux images entières
    for set_name, name in [("Set14", "img_013"), ("Set5", "img_003")]:
        sub = df[(df.set == set_name) & (df.image == name)]
        if sub.empty:
            continue
        hr = np.asarray(mod_crop(load_rgb(Path(cfg["data"]["test_dirs"][set_name]) / f"{name}.png"), scale))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
        for ax, m in zip(axes, METHODS):
            sr = np.asarray(load_rgb(R / "sr" / m / set_name / f"{name}.png"))
            ax.imshow(sr)
            mk = np.zeros(hr.shape[:2])
            for _, r in sub[(sub.method == m)].iterrows():
                if r.categorie == "invention":
                    mk[int(r.y):int(r.y) + P, int(r.x):int(r.x) + P] = 1
                elif r.categorie == "perte de détail":
                    mk[int(r.y):int(r.y) + P, int(r.x):int(r.x) + P] = np.maximum(mk[int(r.y):int(r.y) + P, int(r.x):int(r.x) + P], 0.5)
            ov = np.zeros((*mk.shape, 4)); ov[mk == 1] = [1, 0, 0, 0.45]; ov[mk == 0.5] = [0, 0.4, 1, 0.35]
            ax.imshow(ov); ax.set_title(f"{LABELS[m]}  (rouge = invention, bleu = flou)", fontsize=9); ax.axis("off")
        plt.tight_layout(); plt.savefig(fig_dir / f"carte_{set_name}_{name}.png", dpi=100); plt.close()
    print("Catalogue :", len(chosen), "cas ->", fig_dir / "catalogue.png")


if __name__ == "__main__":
    main()
