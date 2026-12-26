"""Training data.

Default: "moving shapes", short clips of one coloured shape bouncing around a
black frame, generated on the fly. No download needed, and the label (which
shape) gives the model something to be conditioned on.

Your own clips: an .npz file with `videos` (N, T, H, W, 3) uint8 and optional
`labels` (N,) integers.
"""

from __future__ import annotations

import numpy as np
import torch

CLASSES = ["square", "circle", "cross"]


def make_clip(rng: np.random.Generator, label: int, frames: int, size: int) -> np.ndarray:
    """One clip as uint8 (T, H, W, 3)."""
    r = rng.uniform(size / 8, size / 5)
    pos = rng.uniform(r, size - r, 2)
    vel = rng.uniform(size / 32, size / 10, 2) * rng.choice([-1, 1], 2)
    colour = rng.integers(96, 256, 3)
    yy, xx = np.mgrid[0:size, 0:size]
    clip = np.zeros((frames, size, size, 3), dtype=np.uint8)
    for f in range(frames):
        dx, dy = np.abs(xx - pos[0]), np.abs(yy - pos[1])
        if label == 0:
            mask = (dx <= r) & (dy <= r)
        elif label == 1:
            mask = dx**2 + dy**2 <= r**2
        else:
            mask = ((dx <= r / 3) & (dy <= r)) | ((dy <= r / 3) & (dx <= r))
        clip[f][mask] = colour
        pos += vel
        for a in range(2):  # bounce off the walls
            if pos[a] < r or pos[a] > size - r:
                vel[a] = -vel[a]
                pos[a] = np.clip(pos[a], r, size - r)
    return clip


def to_tensor(videos: np.ndarray) -> torch.Tensor:
    """uint8 (N, T, H, W, 3) -> float (N, 3, T, H, W) in [-1, 1]."""
    return torch.from_numpy(videos).permute(0, 4, 1, 2, 3).float() / 127.5 - 1.0


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float (N, 3, T, H, W) in [-1, 1] -> uint8 (N, T, H, W, 3)."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 4, 1).cpu().numpy()


class MovingShapes:
    n_classes = len(CLASSES)

    def __init__(self, frames: int, size: int, seed: int = 0):
        self.frames, self.size = frames, size
        self.rng = np.random.default_rng(seed)

    def batch(self, n: int):
        labels = self.rng.integers(0, self.n_classes, n)
        clips = np.stack([make_clip(self.rng, int(c), self.frames, self.size) for c in labels])
        return to_tensor(clips), torch.from_numpy(labels).long()


class NpzVideos:
    def __init__(self, path: str, frames: int, size: int, seed: int = 0):
        data = np.load(path)
        self.videos = data["videos"]
        if self.videos.shape[1:] != (frames, size, size, 3):
            raise ValueError(f"expected clips of shape ({frames}, {size}, {size}, 3), "
                             f"got {self.videos.shape[1:]}")
        self.labels = data["labels"] if "labels" in data else np.zeros(len(self.videos), dtype=np.int64)
        self.n_classes = int(self.labels.max()) + 1
        self.rng = np.random.default_rng(seed)

    def batch(self, n: int):
        ix = self.rng.integers(0, len(self.videos), n)
        return to_tensor(self.videos[ix]), torch.from_numpy(self.labels[ix]).long()
