"""Train the video model from scratch.

    python -m osvideo.train --preset tiny --steps 3000 --out out

Trains on generated "moving shapes" clips unless --data points to your own .npz.
Uses a GPU automatically when one is available. Add --resume to continue a run.
"""

from __future__ import annotations

import argparse
import copy
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import CLASSES, MovingShapes, NpzVideos
from .flow import loss_fn
from .model import PRESETS, VideoConfig, VideoDiT


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    ap.add_argument("--data", default=None, help=".npz with your own clips (default: moving shapes)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = pick_device()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True) if args.resume and ckpt_path.exists() else None
    preset = PRESETS[args.preset]
    frames, size = (ckpt["config"]["frames"], ckpt["config"]["size"]) if ckpt else (preset["frames"], preset["size"])
    data = NpzVideos(args.data, frames, size, args.seed) if args.data else MovingShapes(frames, size, args.seed)
    classes = CLASSES if not args.data else [str(i) for i in range(data.n_classes)]

    cfg = VideoConfig(**ckpt["config"]) if ckpt else VideoConfig(n_classes=data.n_classes, **preset)
    model = VideoDiT(cfg).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)  # smoothed copy of the weights, used for sampling
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    step = 0
    if ckpt:
        model.load_state_dict(ckpt["raw"])
        ema.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]

    use_amp = device == "cuda"
    ctx = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"device {device} | {model.num_params() / 1e6:.2f}M parameters | "
          f"clips {cfg.frames}x{cfg.size}x{cfg.size} | starting at step {step}")

    def save():
        torch.save({"model": ema.state_dict(), "raw": model.state_dict(), "optimizer": opt.state_dict(),
                    "config": asdict(cfg), "classes": classes, "step": step}, ckpt_path)

    t0, running = time.time(), 0.0
    while step < args.steps:
        for group in opt.param_groups:
            group["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
        x0, y = data.batch(args.batch_size)
        with ctx:
            loss = loss_fn(model, x0.to(device), y.to(device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1

        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.lerp_(p, 1 - decay)

        running += loss.item()
        if step % args.log_every == 0:
            print(f"step {step:6d} | loss {running / args.log_every:.4f} | {time.time() - t0:.0f}s")
            running = 0.0
        if step % args.save_every == 0:
            save()
    save()
    print(f"done. checkpoint at {ckpt_path}")


if __name__ == "__main__":
    main()
