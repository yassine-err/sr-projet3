"""Diffusion conditionnelle légère pour la super-résolution (SR3 réduit).

Idée : au lieu de générer l'image HR complète, le modèle génère le *résidu* r = HR - bicubique(LR),
conditionné par l'image bicubique. Le résidu ne contient que les hautes fréquences, ce qui rend le
problème beaucoup plus simple pour un petit U-Net.
  * schedule cosinus (Nichol & Dhariwal 2021), T = 1000
  * paramétrisation v (Salimans & Ho 2022), stable pour un échantillonnage en peu d'étapes
  * échantillonneur DDIM (Song et al. 2021) : 10 à 50 étapes au lieu de 1000
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import bicubic_up


class ResidualDiffusion:
    def __init__(self, model, scale=4, T=1000, res_scale=8.0):
        self.model, self.scale, self.T = model, scale, T
        self.res_scale = res_scale  # le résidu est petit (écart-type ~0.05) : on le normalise
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float64) / T
        ab = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        ab = (ab / ab[0]).clamp(1e-5, 1.0)
        self.alpha_bar = ab[1:].float()  # alpha_bar[t] pour t = 0..T-1

    def _ab(self, t, device):
        return self.alpha_bar.to(device)[t][:, None, None, None]

    def loss(self, lr, hr):
        cond = bicubic_up(lr, self.scale)
        x0 = (hr - cond) * self.res_scale
        t = torch.randint(0, self.T, (hr.shape[0],), device=hr.device)
        ab = self._ab(t, hr.device)
        noise = torch.randn_like(x0)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
        v_target = ab.sqrt() * noise - (1 - ab).sqrt() * x0
        return F.mse_loss(self.model(x_t, cond, t), v_target)

    @torch.no_grad()
    def sample(self, lr, steps=20, eta=0.0, generator=None, return_cond=False):
        cond = bicubic_up(lr, self.scale)
        x = torch.randn(cond.shape, generator=generator, device="cpu").to(cond.device)
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()
        for i, t in enumerate(ts):
            tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
            ab = self._ab(tt, x.device)
            v = self.model(x, cond, tt)
            x0 = ab.sqrt() * x - (1 - ab).sqrt() * v
            eps = (1 - ab).sqrt() * x + ab.sqrt() * v
            if i == len(ts) - 1:
                x = x0
                break
            ab_prev = self._ab(torch.full_like(tt, ts[i + 1]), x.device)
            sigma = eta * ((1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)).sqrt()
            noise = torch.randn(x.shape, generator=generator, device="cpu").to(x.device)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * noise
        sr = (cond + x / self.res_scale).clamp(0, 1)
        return (sr, cond) if return_cond else sr
