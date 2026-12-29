"""Pertes pour le GAN : perceptuelle VGG19 + adversariale relativiste (ESRGAN).

Les poids VGG19 ImageNet sont chargés soit depuis torchvision (Colab), soit depuis le fichier
officiel Keras `vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5` (mêmes poids d'origine Oxford/Caffe)
quand download.pytorch.org n'est pas accessible.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

VGG19_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512]
KERAS_NAMES = [f"block{b}_conv{c}" for b, n in [(1, 2), (2, 2), (3, 4), (4, 4), (5, 4)] for c in range(1, n + 1)]


def _vgg19_features():
    layers, c = [], 3
    for v in VGG19_CFG:
        if v == "M":
            layers.append(nn.MaxPool2d(2, 2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU(inplace=False)]
            c = v
    return nn.Sequential(*layers)


class VGGPerceptual(nn.Module):
    """Distance L1 entre activations VGG19 conv5_4 *avant* ReLU (comme ESRGAN)."""

    def __init__(self, keras_h5: str | None = None, layer_idx: int = 34):
        super().__init__()
        feats = _vgg19_features()
        if keras_h5 and Path(keras_h5).exists():
            import h5py
            convs = [m for m in feats if isinstance(m, nn.Conv2d)]
            with h5py.File(keras_h5, "r") as f:
                for conv, name in zip(convs, KERAS_NAMES):
                    g = f[name]
                    w = [g[k][()] for k in g.keys() if "_W" in k][0]  # (kh, kw, in, out)
                    b = [g[k][()] for k in g.keys() if "_b" in k][0]
                    conv.weight.data = torch.from_numpy(w).permute(3, 2, 0, 1).contiguous()
                    conv.bias.data = torch.from_numpy(b)
            self.mode = "caffe"  # entrée BGR 0-255 moins la moyenne ImageNet
        else:
            import torchvision
            feats = torchvision.models.vgg19(weights="IMAGENET1K_V1").features
            self.mode = "torch"
        self.net = feats[:layer_idx + 1].eval()  # index 34 = conv5_4 (avant ReLU)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean_t", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std_t", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("mean_c", torch.tensor([103.939, 116.779, 123.68]).view(1, 3, 1, 1))

    def prep(self, x):
        if self.mode == "caffe":
            return x.flip(1) * 255.0 - self.mean_c
        return (x - self.mean_t) / self.std_t

    def forward(self, sr, hr):
        loss = F.l1_loss(self.net(self.prep(sr)), self.net(self.prep(hr)).detach())
        # entrée caffe (0-255) ~57,6 fois plus grande qu'une entrée normalisée torchvision :
        # on ramène la perte à la même échelle pour garder les pondérations ESRGAN
        return loss / 57.6 if self.mode == "caffe" else loss


def relativistic_g_loss(d_real, d_fake):
    return 0.5 * (F.binary_cross_entropy_with_logits(d_real - d_fake.mean(), torch.zeros_like(d_real)) +
                  F.binary_cross_entropy_with_logits(d_fake - d_real.mean(), torch.ones_like(d_fake)))


def relativistic_d_loss(d_real, d_fake):
    return 0.5 * (F.binary_cross_entropy_with_logits(d_real - d_fake.mean(), torch.ones_like(d_real)) +
                  F.binary_cross_entropy_with_logits(d_fake - d_real.mean(), torch.zeros_like(d_fake)))
