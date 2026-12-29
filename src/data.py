"""Données du projet 3 : paires HR/LR obtenues par réduction bicubique (PIL).

Deux sources possibles :
  * DIV2K (Colab) : images 2K découpées en tuiles 480x480 sur disque (voir notebooks/01_donnees.ipynb)
  * dossier d'images quelconque (exécution locale CPU) : images chargées en RAM.
La même fonction `degrade` est utilisée partout pour que la comparaison des méthodes soit équitable.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def list_images(*dirs) -> list[Path]:
    files = []
    for d in dirs:
        files += [p for p in sorted(Path(d).rglob("*")) if p.suffix.lower() in IMG_EXT]
    return files


def load_rgb(path) -> Image.Image:
    return Image.open(path).convert("RGB")


def degrade(hr: Image.Image, scale: int = 4) -> Image.Image:
    """Dégradation unique du projet : réduction bicubique (PIL, avec anti-repliement)."""
    return hr.resize((hr.width // scale, hr.height // scale), Image.BICUBIC)


def mod_crop(img: Image.Image, scale: int = 4) -> Image.Image:
    return img.crop((0, 0, img.width - img.width % scale, img.height - img.height % scale))


def to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255.0)


def to_pil(t: torch.Tensor) -> Image.Image:
    a = t.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def augment(img: Image.Image) -> Image.Image:
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if random.random() < 0.5:
        img = img.transpose(Image.ROTATE_90)
    return img


class SRTrainDataset(Dataset):
    """Patches HR aléatoires + version LR bicubique, générés à la volée.

    in_memory=True : toutes les images sont gardées en RAM (petits jeux, exécution CPU).
    in_memory=False : lecture disque à chaque fois (tuiles DIV2K sur Colab).
    """

    def __init__(self, files, patch=96, scale=4, length=None, in_memory=True):
        self.files = list(files)
        assert self.files, "aucune image d'entraînement trouvée"
        self.patch, self.scale = patch, scale
        self.length = length or len(self.files)
        self.cache = [load_rgb(f) for f in self.files] if in_memory else None

    def __len__(self):
        return self.length

    def _get(self, i):
        return self.cache[i] if self.cache is not None else load_rgb(self.files[i])

    def __getitem__(self, idx):
        hr = self._get(random.randrange(len(self.files)))
        p = self.patch
        x = random.randint(0, hr.width - p)
        y = random.randint(0, hr.height - p)
        hr = augment(hr.crop((x, y, x + p, y + p)))
        return to_tensor(degrade(hr, self.scale)), to_tensor(hr)


class SREvalDataset(Dataset):
    """Images complètes (recadrées à un multiple du facteur) pour validation / test."""

    def __init__(self, files, scale=4):
        self.files = list(files)
        self.scale = scale

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        hr = mod_crop(load_rgb(self.files[i]), self.scale)
        return to_tensor(degrade(hr, self.scale)), to_tensor(hr), self.files[i].stem
