"""Figures du rapport : courbes d'entraînement, comparaisons zoomées, compromis qualité / vitesse."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import list_images, load_rgb, mod_crop
from .train import load_cfg

METHODS = ["bicubique", "edsr_l1", "gan", "diffusion"]
LABELS = {"bicubique": "Bicubique", "edsr_l1": "EDSR (L1)", "gan": "GAN", "diffusion": "Diffusion"}
LABELS["diffusion_2etapes"] = "Diffusion (2 étapes)"
ALL = METHODS + ["diffusion_2etapes"]
COLORS = {"diffusion_2etapes": "#8fd1b2", "bicubique": "#8a8a8a", "edsr_l1": "#2f6db5", "gan": "#d1495b", "diffusion": "#2a9d6f"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def training_curves(run_dir, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for ax, m, title in zip(axes, ["edsr", "gan", "diffusion"],
                            ["EDSR : perte L1", "GAN : perte totale du générateur", "Diffusion : perte v (MSE)"]):
        p = Path(run_dir) / "logs" / f"{m}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        ax.plot(d.iter, d.loss, color="#2f6db5", lw=1.4)
        ax.set_title(title); ax.set_xlabel("itération")
        if d.val_psnr.notna().any():
            a2 = ax.twinx(); v = d.dropna(subset=["val_psnr"])
            a2.plot(v.iter, v.val_psnr, "o-", color="#d1495b", ms=3, lw=1.2); a2.set_ylabel("PSNR-Y validation (dB)", color="#d1495b")
            a2.spines["top"].set_visible(False)
    plt.tight_layout(); plt.savefig(out / "courbes_entrainement.png", dpi=130); plt.close()


def zoom_grid(cfg, R, out, cases):
    """cases = [(set, image, (y, x, taille))]"""
    cols = ["HR (vérité)"] + [LABELS[m] for m in METHODS]
    fig, axes = plt.subplots(len(cases), 6, figsize=(17, 2.95 * len(cases)),
                             gridspec_kw={"width_ratios": [1.6, 1, 1, 1, 1, 1]})
    axes = np.atleast_2d(axes)
    for i, (s, name, (y, x, c)) in enumerate(cases):
        hr = np.asarray(mod_crop(load_rgb(Path(cfg["data"]["test_dirs"][s]) / f"{name}.png"), cfg["scale"]))
        axes[i, 0].imshow(hr); axes[i, 0].add_patch(plt.Rectangle((x, y), c, c, fill=False, ec="red", lw=2))
        axes[i, 0].set_title(f"{s}/{name}" if i else f"Image complète — {s}/{name}", fontsize=9)
        for j, im in enumerate([hr] + [np.asarray(load_rgb(R / "sr" / m / s / f"{name}.png")) for m in METHODS]):
            axes[i, j + 1].imshow(im[y:y + c, x:x + c], interpolation="nearest")
            if i == 0:
                axes[i, j + 1].set_title(cols[j], fontsize=10)
        for a in axes[i]:
            a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(out / "comparaison_zoom.png", dpi=120); plt.close()


def tradeoffs(R, out):
    s = pd.read_csv(R / "tables" / "summary.csv")
    st = pd.read_csv(R / "tables" / "diffusion_steps.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for m in ALL:
        d = s[(s.method == m)]
        axes[0].scatter(d.perceptual, d.psnr, color=COLORS[m], s=70, label=LABELS[m], zorder=3)
        for _, r in d.iterrows():
            axes[0].annotate(r.set, (r.perceptual, r.psnr), textcoords="offset points", xytext=(5, 3), fontsize=8)
    axes[0].set_xlabel("distance perceptuelle (plus bas = mieux)"); axes[0].set_ylabel("PSNR-Y (dB)")
    axes[0].set_title("Compromis fidélité / perception"); axes[0].legend(frameon=False, fontsize=8)
    d14 = s[s.set == "Set14"].set_index("method").reindex([m for m in ALL if m in set(s.method)])
    axes[1].bar([LABELS[m].replace(" (2", "\n(2") for m in d14.index], d14.sec_per_img, color=[COLORS[m] for m in d14.index])
    axes[1].set_yscale("log"); axes[1].set_ylabel("secondes / image (log)"); axes[1].set_title("Vitesse (Set14, CPU 2 cœurs)")
    for k, v in enumerate(d14.sec_per_img):
        axes[1].text(k, v * 1.15, f"{v:.2f}s", ha="center", fontsize=8)
    axes[2].plot(st.steps, st.psnr, "o-", color=COLORS["diffusion"])
    axes[2].set_xscale("log"); axes[2].set_xlabel("étapes DDIM"); axes[2].set_ylabel("PSNR-Y Set5 (dB)", color=COLORS["diffusion"])
    a2 = axes[2].twinx(); a2.plot(st.steps, st.sec_per_img, "s--", color="#555"); a2.set_ylabel("s / image", color="#555")
    a2.spines["top"].set_visible(False)
    axes[2].set_title("Diffusion : qualité vs nombre d'étapes")
    plt.tight_layout(); plt.savefig(out / "compromis.png", dpi=130); plt.close()


def diversity(cfg, R, out, s="Set14", name="img_013", box=(120, 200, 96)):
    y, x, c = box
    hr = np.asarray(mod_crop(load_rgb(Path(cfg["data"]["test_dirs"][s]) / f"{name}.png"), cfg["scale"]))
    samples = sorted((R / "diffusion_samples" / s).glob(f"{name}_s*.png"))
    std = np.load(R / "diffusion_samples" / s / f"{name}_std.npy")
    fig, axes = plt.subplots(1, len(samples) + 2, figsize=(2.6 * (len(samples) + 2), 2.9))
    axes[0].imshow(hr[y:y + c, x:x + c], interpolation="nearest"); axes[0].set_title("HR")
    for k, p in enumerate(samples):
        axes[k + 1].imshow(np.asarray(load_rgb(p))[y:y + c, x:x + c], interpolation="nearest"); axes[k + 1].set_title(f"tirage {k + 1}")
    im = axes[-1].imshow(std[y:y + c, x:x + c], cmap="magma", vmin=0, vmax=float(np.percentile(std, 99))); axes[-1].set_title("écart-type")
    for a in axes:
        a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(out / "diversite_diffusion.png", dpi=120); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cases", default=None, help="fichier csv set,image,y,x,taille pour la figure zoom")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    R = Path(args.results); out = R / "figures"; out.mkdir(parents=True, exist_ok=True)
    training_curves(cfg["out_dir"], out)
    tradeoffs(R, out)
    if args.cases:
        c = pd.read_csv(args.cases)
        zoom_grid(cfg, R, out, [(r.set, r.image, (int(r.y), int(r.x), int(r.taille))) for _, r in c.iterrows()])
    print("figures ->", out)


if __name__ == "__main__":
    main()
