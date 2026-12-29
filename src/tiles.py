"""Découpe les images 2K de DIV2K en tuiles 480x480 (pas 240) pour un chargement rapide sur Colab.

    python -m src.tiles data/raw/DIV2K_train_HR /content/sr_data/train_tiles
"""
import sys
from pathlib import Path

from PIL import Image


def make_tiles(src, dst, tile=480, step=240):
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(src).glob("*.png")):
        img = Image.open(p).convert("RGB"); W, H = img.size
        xs = list(range(0, W - tile + 1, step)); ys = list(range(0, H - tile + 1, step))
        if xs[-1] != W - tile: xs.append(W - tile)
        if ys[-1] != H - tile: ys.append(H - tile)
        for y in ys:
            for x in xs:
                img.crop((x, y, x + tile, y + tile)).save(dst / f"{p.stem}_{y}_{x}.png", compress_level=1)
                n += 1
    print(n, "tuiles ->", dst)


if __name__ == "__main__":
    make_tiles(sys.argv[1], sys.argv[2])
