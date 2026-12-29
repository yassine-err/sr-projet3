"""Entraînement des trois modèles appris : edsr (L1), gan (affinage perceptuel + adversarial), diffusion (SR3-lite).

Exemple :
    python -m src.train --config configs/local_cpu.yaml --model edsr
    python -m src.train --config configs/colab_div2k.yaml --model diffusion
"""
from __future__ import annotations

import argparse
import copy
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data import SRTrainDataset, SREvalDataset, list_images
from .diffusion import ResidualDiffusion
from .losses import VGGPerceptual, relativistic_d_loss, relativistic_g_loss
from .metrics import psnr_y, tensor_to_uint8
from .models import EDSRLite, PatchDiscriminator, SR3Lite, count_params


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def split_files(cfg):
    d = cfg["data"]
    train = list_images(*d["train_dirs"])
    valid = list_images(*d["valid_dirs"]) if d.get("valid_dirs") else []
    if d.get("valid_from_train"):  # n premières images de chaque dossier -> validation
        train, valid = [], []
        for folder in d["train_dirs"]:
            fs = list_images(folder)
            valid += fs[: d["valid_from_train"]]
            train += fs[d["valid_from_train"]:]
    return train, valid


def build_edsr(cfg):
    m = cfg["edsr"]
    return EDSRLite(cfg["scale"], m["n_feats"], m["n_blocks"])


def build_diffusion(cfg):
    m = cfg["diffusion"]
    unet = SR3Lite(m["base"], tuple(m["mults"]))
    return unet, ResidualDiffusion(unet, cfg["scale"], m["T"], m["res_scale"])


@torch.no_grad()
def quick_val(model_fn, valid, scale, crop=192, device="cpu"):
    """PSNR-Y sur un recadrage central de chaque image de validation (rapide)."""
    ps = []
    for lr, hr, _ in valid:
        H, W = hr.shape[1:]
        c = min(crop, H, W) // scale * scale
        y, x = (H - c) // 2 // scale * scale, (W - c) // 2 // scale * scale
        hr_c = hr[:, y:y + c, x:x + c]
        lr_c = lr[:, y // scale:(y + c) // scale, x // scale:(x + c) // scale]
        sr = model_fn(lr_c[None].to(device))[0]
        ps.append(psnr_y(tensor_to_uint8(sr), tensor_to_uint8(hr_c), scale))
    return float(np.mean(ps))


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.m.parameters(), model.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", choices=["edsr", "gan", "diffusion"], required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    tc = cfg[args.model]["train"]
    seed = cfg.get("seed", 42)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    scale = cfg["scale"]
    out = Path(cfg["out_dir"]); (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)

    train_files, valid_files = split_files(cfg)
    ds = SRTrainDataset(train_files, tc["patch"], scale, length=10 ** 7, in_memory=cfg["data"].get("in_memory", True))
    dl = iter(DataLoader(ds, batch_size=tc["batch"], num_workers=cfg["data"].get("workers", 0), drop_last=True))
    valid = SREvalDataset(valid_files, scale)
    print(f"[{args.model}] {len(train_files)} images train | {len(valid_files)} valid | device={device}", flush=True)

    # ------------------------------------------------------------------ modèles
    if args.model == "edsr":
        G = build_edsr(cfg).to(device)
        params = list(G.parameters())
    elif args.model == "gan":
        G = build_edsr(cfg).to(device)
        G.load_state_dict(torch.load(out / "checkpoints" / "edsr.pth", map_location=device))
        D = PatchDiscriminator(cfg["gan"]["d_feats"]).to(device)
        vgg = VGGPerceptual(cfg["gan"].get("vgg_keras_h5")).to(device)
        optD = torch.optim.Adam(D.parameters(), tc["lr"], betas=(0.9, 0.99))
        params = list(G.parameters())
        w = cfg["gan"]["weights"]
    else:
        G, diff = build_diffusion(cfg)
        G = G.to(device)
        params = list(G.parameters())
        ema = EMA(G, cfg["diffusion"]["ema"])
    print(f"[{args.model}] paramètres = {count_params(G):,}", flush=True)
    opt = torch.optim.Adam(params, tc["lr"], betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tc["iters"], eta_min=tc["lr"] * 0.05)

    log = open(out / "logs" / f"{args.model}.csv", "w", newline="")
    wr = csv.writer(log); wr.writerow(["iter", "seconds", "loss", "extra", "val_psnr"])
    t0 = time.time(); it = 0; run = []
    budget = tc.get("minutes", 1e9) * 60
    while it < tc["iters"] and time.time() - t0 < budget:
        lr, hr = next(dl)
        lr, hr = lr.to(device), hr.to(device)
        extra = ""
        if args.model == "edsr":
            loss = (G(lr) - hr).abs().mean()
        elif args.model == "gan":
            sr = G(lr)
            # --- discriminateur
            d_loss = relativistic_d_loss(D(hr), D(sr.detach()))
            optD.zero_grad(); d_loss.backward(); optD.step()
            # --- générateur
            d_real, d_fake = D(hr).detach(), D(sr)
            l_pix = (sr - hr).abs().mean()
            l_per = vgg(sr, hr)
            l_adv = relativistic_g_loss(d_real, d_fake)
            loss = w["pixel"] * l_pix + w["perceptual"] * l_per + w["adv"] * l_adv
            extra = f"pix={l_pix.item():.4f};per={l_per.item():.4f};adv={l_adv.item():.3f};D={d_loss.item():.3f}"
        else:
            loss = diff.loss(lr, hr)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); it += 1
        if args.model == "diffusion":
            ema.update(G)
        run.append(loss.item())
        if it % tc["log_every"] == 0 or it == 1:
            vp = ""
            if args.model != "diffusion" and it % tc["val_every"] == 0:
                G.eval(); vp = round(quick_val(G, valid, scale, device=device), 3); G.train()
            el = time.time() - t0
            wr.writerow([it, round(el, 1), round(float(np.mean(run)), 5), extra, vp]); log.flush()
            print(f"[{args.model}] it {it:5d} | {el / 60:5.1f} min | loss {np.mean(run):.5f} {extra} {('| val PSNR ' + str(vp)) if vp != '' else ''}", flush=True)
            run = []
    final = ema.m if args.model == "diffusion" else G
    torch.save(final.state_dict(), out / "checkpoints" / f"{args.model}.pth")
    if args.model != "diffusion":
        final.eval(); vp = quick_val(final, valid, scale, device=device)
        print(f"[{args.model}] PSNR validation final : {vp:.3f}", flush=True)
    print(f"[{args.model}] terminé : {it} itérations en {(time.time() - t0) / 60:.1f} min", flush=True)
    log.close()


if __name__ == "__main__":
    main()
