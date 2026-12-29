"""Téléchargement des données (aucune image n'est versionnée dans Git).

    python data/download.py --bench            # Set5, Set14, BSD100, Urban100 (~160 Mo, GitHub)
    python data/download.py --div2k 300 50     # sous-ensemble DIV2K (300 train + 50 valid) — Colab

Sources :
  * Set5 / Set14 / BSD100 / Urban100 : versions HR publiées avec SelfExSR (Huang et al., CVPR 2015)
    https://github.com/jbhuang0604/SelfExSR/tree/master/data
  * DIV2K : https://data.vision.ee.ethz.ch/cvl/DIV2K/ (Agustsson & Timofte, CVPRW 2017)
"""
from __future__ import annotations

import argparse
import random
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
BENCH = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100}
GH = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data/{s}/image_SRF_4/img_{i:03d}_SRF_4_HR.png"
DIV2K = {"train": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
         "valid": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"}


def bench():
    jobs = []
    for s, n in BENCH.items():
        (RAW / s).mkdir(parents=True, exist_ok=True)
        jobs += [(GH.format(s=s, i=i), RAW / s / f"img_{i:03d}.png") for i in range(1, n + 1)]

    def get(j):
        url, dst = j
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, jobs))
    for s in BENCH:
        print(s, len(list((RAW / s).glob("*.png"))), "images")


def div2k(n_train, n_valid, seed=42):
    """Extrait n images au hasard de l'archive distante (remotezip), sans garder l'archive."""
    for split, n in [("train", n_train), ("valid", n_valid)]:
        out = RAW / f"DIV2K_{split}_HR"; out.mkdir(parents=True, exist_ok=True)
        if len(list(out.glob("*.png"))) >= n:
            continue
        try:
            from remotezip import RemoteZip
            zf = RemoteZip(DIV2K[split])
        except Exception:
            z = Path("/tmp") / Path(DIV2K[split]).name
            urllib.request.urlretrieve(DIV2K[split], z)
            zf = zipfile.ZipFile(z)
        names = sorted(x for x in zf.namelist() if x.endswith(".png"))
        random.Random(seed).shuffle(names)
        for name in sorted(names[:n]):
            with zf.open(name) as src, open(out / Path(name).name, "wb") as dst:
                shutil.copyfileobj(src, dst)
        zf.close()
        (HERE / "splits").mkdir(exist_ok=True)
        (HERE / "splits" / f"div2k_{split}.txt").write_text("\n".join(sorted(p.name for p in out.glob("*.png"))))
        print(split, n, "images ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--div2k", nargs=2, type=int, metavar=("N_TRAIN", "N_VALID"))
    a = ap.parse_args()
    if a.bench:
        bench()
    if a.div2k:
        div2k(*a.div2k)
