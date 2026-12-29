"""Démo interactive du projet 3 : charger une petite image, choisir une méthode, comparer avec zoom.

    python demo/app.py --config configs/local_cpu.yaml          # en local
    (sur Colab : notebooks/07_demo.ipynb, lien public share=True)

Deux modes :
  * « Agrandir mon image »            : l'image chargée est traitée comme l'entrée basse résolution.
  * « Simuler (réduire puis agrandir) »: l'image est d'abord réduite x4, ce qui permet de comparer
                                         au vrai original et d'afficher PSNR / SSIM.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import degrade, mod_crop, to_pil, to_tensor  # noqa: E402
from src.metrics import psnr_y, ssim_y  # noqa: E402
from src.models import Bicubic  # noqa: E402
from src.train import build_diffusion, build_edsr, load_cfg  # noqa: E402

MAX_LR_SIDE = 256  # au-delà, l'image d'entrée est réduite (temps de calcul sur CPU)


def load_models(cfg):
    ck = ROOT / cfg["out_dir"] / "checkpoints"
    edsr = build_edsr(cfg); edsr.load_state_dict(torch.load(ck / "edsr.pth", map_location="cpu")); edsr.eval()
    gan = build_edsr(cfg); gan.load_state_dict(torch.load(ck / "gan.pth", map_location="cpu")); gan.eval()
    unet, diff = build_diffusion(cfg); unet.load_state_dict(torch.load(ck / "diffusion.pth", map_location="cpu")); unet.eval()
    return {"Bicubique": Bicubic(cfg["scale"]), "EDSR (L1)": edsr, "GAN": gan}, diff


def build_app(cfg):
    scale = cfg["scale"]
    models, diff = load_models(cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for m in list(models.values()) + [diff.model]:
        m.to(device)

    def run(img, method, mode, steps, seed):
        if img is None:
            raise gr.Error("Chargez une image.")
        img = img.convert("RGB")
        ref = None
        if mode.startswith("Simuler"):
            ref = mod_crop(img, scale)
            if max(ref.size) > MAX_LR_SIDE * scale:
                k = MAX_LR_SIDE * scale / max(ref.size)
                ref = mod_crop(ref.resize((int(ref.width * k), int(ref.height * k)), Image.BICUBIC), scale)
            lr = degrade(ref, scale)
        else:
            lr = img
            if max(lr.size) > MAX_LR_SIDE:
                k = MAX_LR_SIDE / max(lr.size)
                lr = lr.resize((int(lr.width * k), int(lr.height * k)), Image.BICUBIC)
            lr = lr.crop((0, 0, lr.width // 4 * 4, lr.height // 4 * 4))  # U-Net : multiple de 4
        x = to_tensor(lr)[None].to(device)
        t = time.perf_counter()
        with torch.no_grad():
            if method == "Diffusion":
                sr = diff.sample(x, steps=int(steps), generator=torch.Generator().manual_seed(int(seed)))
            else:
                sr = models[method](x).clamp(0, 1)
        dt = time.perf_counter() - t
        sr_img = to_pil(sr[0].cpu())
        bic = lr.resize(sr_img.size, Image.BICUBIC)
        info = f"**{method}** — entrée {lr.width}×{lr.height} → sortie {sr_img.width}×{sr_img.height} en {dt:.2f} s"
        if ref is not None:
            a, b = np.asarray(sr_img), np.asarray(ref)
            info += f"  \nPSNR-Y = {psnr_y(a, b, scale):.2f} dB · SSIM = {ssim_y(a, b, scale):.4f} (par rapport à l'original)"
            left = ref
        else:
            left = bic
        if method == "Diffusion":
            info += "  \n⚠️ La diffusion peut inventer des détails plausibles : changez la graine pour voir ce qui varie."
        return (left, sr_img), sr_img, info

    with gr.Blocks(title="Super-résolution à faible coût") as app:
        gr.Markdown("# Super-résolution ×4 à faible coût\nComparez bicubique, EDSR, GAN et diffusion légère. "
                    "Faites glisser le curseur et zoomez pour repérer les détails inventés.")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(type="pil", label="Image")
                mode = gr.Radio(["Simuler (réduire ×4 puis agrandir)", "Agrandir mon image"],
                                value="Simuler (réduire ×4 puis agrandir)", label="Mode")
                method = gr.Radio(["Bicubique", "EDSR (L1)", "GAN", "Diffusion"], value="GAN", label="Méthode")
                steps = gr.Slider(2, 50, value=20, step=1, label="Étapes DDIM (diffusion)")
                seed = gr.Number(value=0, precision=0, label="Graine (diffusion)")
                btn = gr.Button("Agrandir", variant="primary")
            with gr.Column(scale=2):
                slider = gr.ImageSlider(label="Gauche : original (ou bicubique)  |  Droite : résultat", type="pil")
                info = gr.Markdown()
                out = gr.Image(type="pil", label="Résultat (téléchargeable)")
        ex = sorted((ROOT / "data" / "raw" / "Set5").glob("*.png")) + sorted((ROOT / "data" / "raw" / "Set14").glob("*.png"))[:4]
        if ex:
            gr.Examples([[str(p)] for p in ex], inputs=[inp])
        btn.click(run, [inp, method, mode, steps, seed], [slider, out, info])
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "local_cpu.yaml"))
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_app(load_cfg(a.config)).launch(share=a.share, server_port=a.port)
