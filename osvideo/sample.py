"""Generate clips from a trained checkpoint.

    python -m osvideo.sample --ckpt out/ckpt.pt --label circle --n 4 --out out/circle.gif

Writes an animated GIF with the clips side by side, and with --sheet also a PNG
showing every frame (one row per clip).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image

from .data import to_uint8
from .flow import sample
from .model import VideoConfig, VideoDiT
from .train import pick_device


def load(ckpt_path, device=None):
    device = device or pick_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = VideoDiT(VideoConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["classes"], device


def upscale(frames: np.ndarray, k: int) -> np.ndarray:
    return frames.repeat(k, axis=-3).repeat(k, axis=-2)


def save_gif(videos: np.ndarray, path: str, scale: int = 4, fps: int = 8) -> None:
    """videos: uint8 (N, T, H, W, 3). Clips are placed side by side."""
    strip = upscale(np.concatenate(list(videos), axis=2), scale)  # (T, H, N*W, 3)
    frames = [Image.fromarray(f) for f in strip]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)


def save_sheet(videos: np.ndarray, path: str, scale: int = 4) -> None:
    """One row per clip, one column per frame."""
    rows = [np.concatenate(list(v), axis=1) for v in videos]
    Image.fromarray(upscale(np.concatenate(rows, axis=0), scale)).save(path)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="out/ckpt.pt")
    ap.add_argument("--label", default=None, help="class name; default is one clip per class")
    ap.add_argument("--n", type=int, default=4, help="number of clips when --label is given")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/sample.gif")
    ap.add_argument("--sheet", default=None, help="also write a PNG of all frames")
    args = ap.parse_args(argv)

    model, classes, device = load(args.ckpt)
    if args.label is None:
        labels = list(range(len(classes)))
    elif args.label in classes:
        labels = [classes.index(args.label)] * args.n
    else:
        ap.error(f"unknown label {args.label!r}; choose from {classes}")

    y = torch.tensor(labels, dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(args.seed)
    videos = to_uint8(sample(model, y, args.steps, args.guidance, gen))
    save_gif(videos, args.out)
    if args.sheet:
        save_sheet(videos, args.sheet)
    print(f"wrote {len(labels)} clip(s) [{', '.join(classes[i] for i in labels)}] to {args.out}")


if __name__ == "__main__":
    main()
