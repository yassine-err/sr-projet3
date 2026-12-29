"""Évaluation comparative : qualité (PSNR, SSIM, LPIPS), vitesse et mémoire, sur Set5 / Set14.

    python -m src.evaluate --config configs/local_cpu.yaml

Sorties (dans results/) :
  tables/metrics_per_image.csv, tables/summary.csv, tables/diffusion_steps.csv
  sr/<méthode>/<jeu>/<image>.png, diffusion_samples/<jeu>/<image>_s<k>.png
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F

from .data import SREvalDataset, list_images, to_pil
from .metrics import LPIPSMetric, psnr_y, ssim_y, tensor_to_uint8
from .models import Bicubic, count_params
from .train import build_diffusion, build_edsr, load_cfg


class PeakMemory:
    """Pic mémoire pendant un bloc : VRAM sur GPU, mémoire résidente (RSS) du processus sur CPU."""

    def __init__(self, device):
        self.device = device

    def __enter__(self):
        if self.device == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            self.base = torch.cuda.memory_allocated()
        else:
            self.proc = psutil.Process()
            self.base = self.peak = self.proc.memory_info().rss
            self.stop = False
            def poll():
                while not self.stop:
                    self.peak = max(self.peak, self.proc.memory_info().rss)
                    time.sleep(0.005)
            self.th = threading.Thread(target=poll, daemon=True); self.th.start()
        return self

    def __exit__(self, *a):
        if self.device == "cuda":
            torch.cuda.synchronize()
            self.mb = (torch.cuda.max_memory_allocated() - self.base) / 2 ** 20
        else:
            self.stop = True; self.th.join()
            self.mb = (self.peak - self.base) / 2 ** 20


class VGGPerceptualDistance:
    """Repli quand le LPIPS officiel est indisponible : variante « baseline » de LPIPS
    (Zhang et al. 2018) = activations VGG19 normalisées par canal, poids uniformes, 5 couches."""

    LAYERS = [3, 8, 17, 26, 35]  # relu1_2, relu2_2, relu3_4, relu4_4, relu5_4

    def __init__(self, keras_h5, device="cpu"):
        from .losses import VGGPerceptual
        v = VGGPerceptual(keras_h5, layer_idx=35).to(device)
        self.v, self.device = v, device

    @torch.no_grad()
    def __call__(self, a, b):
        xa, xb = self.v.prep(a[None].to(self.device)), self.v.prep(b[None].to(self.device))
        d = 0.0
        for i, layer in enumerate(self.v.net):
            xa, xb = layer(xa), layer(xb)
            if i in self.LAYERS:
                na = xa / (xa.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
                nb = xb / (xb.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
                d += (na - nb).pow(2).sum(1).mean().item()
            if i >= self.LAYERS[-1]:
                break
        return d / len(self.LAYERS)


PROBE = r"""
import sys, time, torch
def hwm():  # pic de mémoire résidente de CE processus (remis à zéro à l'exec, contrairement à ru_maxrss)
    for l in open('/proc/self/status'):
        if l.startswith('VmHWM'):
            return int(l.split()[1])
sys.path.insert(0, '.')
from src.train import load_cfg, build_edsr, build_diffusion
from src.models import Bicubic
from src.data import SREvalDataset, list_images
cfg = load_cfg(sys.argv[1]); m = sys.argv[2]; torch.set_num_threads(cfg.get('threads') or 2)
ds = SREvalDataset(list_images(sys.argv[3]), cfg['scale'])
lr = max((ds[i] for i in range(len(ds))), key=lambda t: t[1].numel())[0][None]
ck = cfg['out_dir'] + '/checkpoints/'
if m == 'bicubique':
    f = Bicubic(cfg['scale'])
elif m in ('edsr_l1', 'gan'):
    net = build_edsr(cfg); net.load_state_dict(torch.load(ck + ('edsr' if m == 'edsr_l1' else 'gan') + '.pth', map_location='cpu')); net.eval(); f = net
else:
    u, d = build_diffusion(cfg); u.load_state_dict(torch.load(ck + 'diffusion.pth', map_location='cpu')); u.eval()
    f = lambda x: d.sample(x, steps=cfg['diffusion'].get('sample_steps', 20))
before = hwm()
with torch.no_grad():
    f(lr)
after = hwm()
print((after - before) / 1024, tuple(lr.shape))
"""


def memory_probe(config, method, folder):
    """Pic de mémoire CPU supplémentaire (Mo) pour agrandir la plus grande image du dossier, mesuré dans
    un processus neuf (VmHWM) : les poids et l'image sont déjà chargés avant la mesure."""
    import subprocess, sys
    out = subprocess.run([sys.executable, "-c", PROBE, config, method, folder], capture_output=True, text=True, check=True)
    mb, shape = out.stdout.strip().split(" ", 1)
    return float(mb), shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--n_samples", type=int, default=4, help="tirages de diffusion pour la variance")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    scale = cfg["scale"]
    ck = Path(cfg["out_dir"]) / "checkpoints"
    R = Path(args.results)
    for d in ["tables", "sr", "diffusion_samples"]:
        (R / d).mkdir(parents=True, exist_ok=True)

    edsr = build_edsr(cfg); edsr.load_state_dict(torch.load(ck / "edsr.pth", map_location="cpu")); edsr.to(device).eval()
    gan = build_edsr(cfg); gan.load_state_dict(torch.load(ck / "gan.pth", map_location="cpu")); gan.to(device).eval()
    unet, diff = build_diffusion(cfg); unet.load_state_dict(torch.load(ck / "diffusion.pth", map_location="cpu")); unet.to(device).eval()
    steps = cfg["diffusion"].get("sample_steps", 20)

    def diff_fn(lr, seed=0, n_steps=steps):
        g = torch.Generator().manual_seed(seed)
        return diff.sample(lr, steps=n_steps, generator=g)

    methods = {
        "bicubique": (Bicubic(scale).to(device), 0),
        "edsr_l1": (edsr, count_params(edsr)),
        "gan": (gan, count_params(gan)),
        "diffusion": (None, count_params(unet)),
    }

    lp = LPIPSMetric(device)
    if lp.available:
        perc, perc_name = lp, "LPIPS (AlexNet, officiel)"
    else:
        perc, perc_name = VGGPerceptualDistance(cfg["gan"]["vgg_keras_h5"], device), "distance perceptuelle VGG19 (proxy LPIPS)"
    print("Métrique perceptuelle :", perc_name, flush=True)

    with torch.no_grad():  # échauffement : la première exécution (allocations) n'est pas mesurée
        x = torch.rand(1, 3, 32, 32, device=device)
        for m, (model, _) in methods.items():
            _ = diff_fn(x, 0, 2) if m == "diffusion" else model(x)

    rows = []
    for set_name, folder in cfg["data"]["test_dirs"].items():
        ds = SREvalDataset(list_images(folder), scale)
        for lr, hr, name in ds:
            lr_b = lr[None].to(device)
            hr_u8 = tensor_to_uint8(hr)
            for m, (model, n_params) in methods.items():
                with torch.no_grad(), PeakMemory(device) as pm:
                    t = time.perf_counter()
                    sr = diff_fn(lr_b, 0) if m == "diffusion" else model(lr_b).clamp(0, 1)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t
                sr = sr[0].cpu()
                sr_u8 = tensor_to_uint8(sr)
                out = R / "sr" / m / set_name; out.mkdir(parents=True, exist_ok=True)
                to_pil(sr).save(out / f"{name}.png")
                rows.append(dict(set=set_name, image=name, method=m, H=hr.shape[1], W=hr.shape[2],
                                 psnr=psnr_y(sr_u8, hr_u8, scale), ssim=ssim_y(sr_u8, hr_u8, scale),
                                 perceptual=perc(sr, hr), seconds=dt, peak_mem_mb=pm.mb, params=n_params))
                print(f"{set_name:5s} {name:8s} {m:10s} PSNR {rows[-1]['psnr']:.2f} SSIM {rows[-1]['ssim']:.4f} "
                      f"P {rows[-1]['perceptual']:.4f} {dt:.2f}s {pm.mb:.0f}Mo", flush=True)
            # tirages supplémentaires de la diffusion (variance = indicateur d'invention)
            o = R / "diffusion_samples" / set_name; o.mkdir(parents=True, exist_ok=True)
            for s in range(args.n_samples):
                to_pil(diff_fn(lr_b, 1000 + s)[0].cpu()).save(o / f"{name}_s{s}.png")

    df = pd.DataFrame(rows)
    df.to_csv(R / "tables" / "metrics_per_image.csv", index=False)
    summ = df.groupby(["set", "method"], sort=False).agg(
        psnr=("psnr", "mean"), ssim=("ssim", "mean"), perceptual=("perceptual", "mean"),
        sec_per_img=("seconds", "mean"), peak_mem_mb=("peak_mem_mb", "max"), params=("params", "first")).reset_index()
    if device == "cpu":  # la mesure en cours d'exécution n'est pas fiable sur CPU (réutilisation de la mémoire)
        big = cfg["data"]["test_dirs"].get("Set14", list(cfg["data"]["test_dirs"].values())[0])
        mem = {m: memory_probe(args.config, m, big) for m in methods}
        summ["peak_mem_mb"] = summ.method.map(lambda m: round(mem[m][0], 1))
        print("mémoire mesurée sur l'entrée", next(iter(mem.values()))[1], flush=True)
    summ.to_csv(R / "tables" / "summary.csv", index=False)
    print(summ.to_string(index=False), flush=True)

    # --- compromis vitesse / qualité de la diffusion selon le nombre d'étapes DDIM (Set5)
    ds = SREvalDataset(list_images(cfg["data"]["test_dirs"]["Set5"]), scale)
    srows = []
    for n in [1, 2, 5, 10, 20, 50]:
        ps, ss, pp, ts = [], [], [], []
        for lr, hr, name in ds:
            t = time.perf_counter(); sr = diff_fn(lr[None].to(device), 0, n)[0].cpu(); ts.append(time.perf_counter() - t)
            ps.append(psnr_y(tensor_to_uint8(sr), tensor_to_uint8(hr), scale))
            ss.append(ssim_y(tensor_to_uint8(sr), tensor_to_uint8(hr), scale)); pp.append(perc(sr, hr))
        srows.append(dict(steps=n, psnr=np.mean(ps), ssim=np.mean(ss), perceptual=np.mean(pp), sec_per_img=np.mean(ts)))
        print("DDIM", srows[-1], flush=True)
    pd.DataFrame(srows).to_csv(R / "tables" / "diffusion_steps.csv", index=False)
    json.dump({"perceptual_metric": perc_name, "device": device, "torch": torch.__version__,
               "threads": torch.get_num_threads()}, open(R / "tables" / "eval_info.json", "w"), indent=2)


if __name__ == "__main__":
    main()
