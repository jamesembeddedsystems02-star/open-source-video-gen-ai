"""Video diffusion transformer (DiT), written from scratch in PyTorch.

A clip (B, C, T, H, W) is cut into small space-time patches, each patch becomes
a token, and a transformer processes all tokens together. The model is told the
noise level t and a class label, and predicts the "velocity" that moves a noisy
clip towards a clean one (flow matching). This is the same overall recipe the
large open video models use; they add a video VAE and a text encoder on top.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VideoConfig:
    frames: int = 8
    size: int = 32  # height and width in pixels
    channels: int = 3
    patch_t: int = 2  # frames per patch
    patch: int = 4  # pixels per patch side
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    n_classes: int = 3


PRESETS = {
    "micro": dict(frames=4, size=16, n_layer=4, n_head=4, n_embd=128),  # ~1M, minutes on CPU
    "tiny": dict(frames=8, size=32, n_layer=4, n_head=4, n_embd=128),  # ~1M, trains on CPU
    "small": dict(frames=16, size=64, n_layer=8, n_head=6, n_embd=384),  # ~15M, one Colab GPU
}


def timestep_embedding(t, dim: int):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * 1000.0 * freqs[None]
    return torch.cat((args.cos(), args.sin()), dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)  # every patch sees every other patch
        return self.proj(y.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    """Transformer block whose normalisation is steered by the conditioning (adaLN-Zero)."""

    def __init__(self, dim: int, n_head: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, n_head)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.mod = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.mod.weight)  # each block starts as the identity function
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, cond):
        s1, b1, g1, s2, b2, g2 = self.mod(cond)[:, None].chunk(6, dim=-1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + s1) + b1)
        return x + g2 * self.mlp(self.norm2(x) * (1 + s2) + b2)


class VideoDiT(nn.Module):
    def __init__(self, cfg: VideoConfig):
        super().__init__()
        if cfg.frames % cfg.patch_t or cfg.size % cfg.patch:
            raise ValueError("frames must divide by patch_t and size by patch")
        if cfg.n_embd % cfg.n_head:
            raise ValueError("n_embd must divide by n_head")
        self.cfg = cfg
        dim = cfg.n_embd
        self.grid = (cfg.frames // cfg.patch_t, cfg.size // cfg.patch, cfg.size // cfg.patch)
        n_tokens = self.grid[0] * self.grid[1] * self.grid[2]
        kernel = (cfg.patch_t, cfg.patch, cfg.patch)

        self.patchify = nn.Conv3d(cfg.channels, dim, kernel_size=kernel, stride=kernel)
        self.pos = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
        self.t_embed = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embed = nn.Embedding(cfg.n_classes + 1, dim)  # last index means "no label"
        self.blocks = nn.ModuleList(Block(dim, cfg.n_head) for _ in range(cfg.n_layer))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_mod = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, cfg.patch_t * cfg.patch * cfg.patch * cfg.channels)
        for layer in (self.final_mod, self.out):  # start by predicting zero
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @property
    def null_label(self) -> int:
        return self.cfg.n_classes

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def unpatchify(self, x):
        c = self.cfg
        B = x.shape[0]
        gt, gh, gw = self.grid
        x = x.view(B, gt, gh, gw, c.patch_t, c.patch, c.patch, c.channels)
        x = x.permute(0, 7, 1, 4, 2, 5, 3, 6)  # B, C, gt, pt, gh, p, gw, p
        return x.reshape(B, c.channels, c.frames, c.size, c.size)

    def forward(self, x, t, y):
        """x: noisy clips (B, C, T, H, W); t: noise level in [0, 1], (B,); y: labels (B,)."""
        tokens = self.patchify(x).flatten(2).transpose(1, 2) + self.pos
        cond = self.t_embed(timestep_embedding(t, 256)) + self.y_embed(y)
        for block in self.blocks:
            tokens = block(tokens, cond)
        shift, scale = self.final_mod(cond)[:, None].chunk(2, dim=-1)
        return self.unpatchify(self.out(self.norm(tokens) * (1 + scale) + shift))
