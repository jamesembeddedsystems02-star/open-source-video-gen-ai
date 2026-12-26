"""Flow matching: the training objective and the sampler.

Training: blend a clean clip x0 with noise, x_t = (1 - t) * x0 + t * noise, and
teach the model to predict the velocity (noise - x0).
Sampling: start from pure noise at t = 1 and follow the predicted velocity down
to t = 0 in a number of small steps.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def loss_fn(model, x0, y, p_uncond: float = 0.1):
    B = x0.shape[0]
    t = torch.rand(B, device=x0.device)
    noise = torch.randn_like(x0)
    tt = t.view(B, 1, 1, 1, 1)
    xt = (1 - tt) * x0 + tt * noise
    # Hide the label sometimes, so the model also learns to generate without one.
    # Sampling then pushes away from the unlabelled prediction (classifier-free guidance).
    drop = torch.rand(B, device=x0.device) < p_uncond
    y = torch.where(drop, torch.full_like(y, model.null_label), y)
    return F.mse_loss(model(xt, t, y), noise - x0)


@torch.no_grad()
def sample(model, y, steps: int = 30, guidance: float = 2.0, generator=None):
    """Generate one clip per label in y. Returns (B, C, T, H, W) in [-1, 1]."""
    c = model.cfg
    device = y.device
    x = torch.randn((len(y), c.channels, c.frames, c.size, c.size), generator=generator).to(device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
    null = torch.full_like(y, model.null_label)
    for i in range(steps):
        t = ts[i].expand(len(y))
        v = model(x, t, y)
        if guidance != 1.0:
            v_uncond = model(x, t, null)
            v = v_uncond + guidance * (v - v_uncond)
        x = x + (ts[i + 1] - ts[i]) * v
    return x.clamp(-1, 1)
