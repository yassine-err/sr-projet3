"""Modèles comparés dans le projet 3.

  * Bicubic       : agrandissement bicubique (référence sans apprentissage)
  * EDSRLite      : réseau convolutif résiduel simple entraîné en L1 (Lim et al., 2017, version réduite)
  * EDSRLite + GAN: même générateur affiné avec perte perceptuelle VGG + adversariale (SRGAN/ESRGAN léger)
  * SR3Lite       : U-Net de diffusion conditionnelle qui génère le résidu HR - bicubique (SR3 / Saharia 2021, réduit)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def bicubic_up(lr: torch.Tensor, scale: int) -> torch.Tensor:
    return F.interpolate(lr, scale_factor=scale, mode="bicubic", align_corners=False)


class Bicubic(nn.Module):
    def __init__(self, scale=4):
        super().__init__()
        self.scale = scale

    def forward(self, lr):
        return bicubic_up(lr, self.scale).clamp(0, 1)


# ----------------------------------------------------------------------------- EDSR-lite
class ResBlock(nn.Module):
    def __init__(self, c, res_scale=1.0):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1))
        self.res_scale = res_scale

    def forward(self, x):
        return x + self.body(x) * self.res_scale


class EDSRLite(nn.Module):
    """EDSR sans batch-norm, avec sortie = bicubique + résidu appris (convergence plus rapide)."""

    def __init__(self, scale=4, n_feats=48, n_blocks=8, res_scale=1.0):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, n_feats, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(n_feats, res_scale) for _ in range(n_blocks)],
                                  nn.Conv2d(n_feats, n_feats, 3, padding=1))
        up = []
        for _ in range(int(math.log2(scale))):
            up += [nn.Conv2d(n_feats, 4 * n_feats, 3, padding=1), nn.PixelShuffle(2), nn.ReLU(inplace=True)]
        self.up = nn.Sequential(*up)
        self.tail = nn.Conv2d(n_feats, 3, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, lr):
        f = self.head(lr)
        f = f + self.body(f)
        return bicubic_up(lr, self.scale) + self.tail(self.up(f))


# ----------------------------------------------------------------------------- Discriminateur
class PatchDiscriminator(nn.Module):
    """Discriminateur convolutif type SRGAN, sortie = carte de logits (un score par zone)."""

    def __init__(self, c=32):
        super().__init__()
        def blk(i, o, s):
            return [nn.utils.spectral_norm(nn.Conv2d(i, o, 3, s, 1)), nn.LeakyReLU(0.2, inplace=True)]
        self.net = nn.Sequential(
            *blk(3, c, 1), *blk(c, c, 2),
            *blk(c, 2 * c, 1), *blk(2 * c, 2 * c, 2),
            *blk(2 * c, 4 * c, 1), *blk(4 * c, 4 * c, 2),
            nn.Conv2d(4 * c, 1, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x * 2 - 1)


# ----------------------------------------------------------------------------- SR3-lite (diffusion)
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device).float() / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class TResBlock(nn.Module):
    def __init__(self, i, o, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, i)
        self.c1 = nn.Conv2d(i, o, 3, padding=1)
        self.t = nn.Linear(tdim, o)
        self.n2 = nn.GroupNorm(8, o)
        self.c2 = nn.Conv2d(o, o, 3, padding=1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class SR3Lite(nn.Module):
    """U-Net compact : entrée = [résidu bruité, image bicubique], sortie = prédiction v."""

    def __init__(self, base=32, mults=(1, 2, 4), tdim=128):
        super().__init__()
        self.tdim = tdim
        self.temb = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        chs = [base * m for m in mults]
        self.inp = nn.Conv2d(6, chs[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = chs[0]
        skips = []
        for i, ch in enumerate(chs):
            self.down.append(TResBlock(c, ch, tdim))
            skips.append(ch)
            c = ch
            self.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
        self.mid = TResBlock(c, c, tdim)
        self.up = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, ch in reversed(list(enumerate(chs))):
            self.up.append(TResBlock(c + skips[i], ch, tdim))
            c = ch
            self.ups.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))

    def forward(self, x_t, cond, t):
        temb = self.temb(timestep_embedding(t, self.tdim))
        h = self.inp(torch.cat([x_t, cond * 2 - 1], 1))
        hs = []
        for blk, pool in zip(self.down, self.pool):
            h = blk(h, temb)
            hs.append(h)
            h = pool(h)
        h = self.mid(h, temb)
        for blk, ups in zip(self.up, self.ups):
            h = blk(torch.cat([h, hs.pop()], 1), temb)
            h = ups(h)
        return self.out(h)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
