import numpy as np
import pytest
import torch

from osvideo.data import MovingShapes, make_clip, to_tensor, to_uint8
from osvideo.flow import loss_fn, sample
from osvideo.model import VideoConfig, VideoDiT
from osvideo.sample import save_gif, save_sheet


def tiny():
    torch.manual_seed(0)
    return VideoDiT(VideoConfig(frames=4, size=16, n_layer=2, n_head=2, n_embd=32))


def test_clips_have_a_moving_shape():
    rng = np.random.default_rng(0)
    for label in range(3):
        clip = make_clip(rng, label, frames=8, size=32)
        assert clip.shape == (8, 32, 32, 3) and clip.dtype == np.uint8
        assert all(frame.any() for frame in clip)  # the shape never leaves the frame
        assert not np.array_equal(clip[0], clip[-1])  # and it moves


def test_tensor_roundtrip():
    x, y = MovingShapes(4, 16).batch(5)
    assert x.shape == (5, 3, 4, 16, 16) and y.shape == (5,)
    assert x.min() >= -1 and x.max() <= 1
    assert torch.equal(to_tensor(to_uint8(x)), x)


def test_unpatchify_inverts_patch_layout():
    model = tiny()
    c = model.cfg
    x = torch.randn(2, c.channels, c.frames, c.size, c.size)
    gt, gh, gw = model.grid
    patches = x.view(2, c.channels, gt, c.patch_t, gh, c.patch, gw, c.patch)
    patches = patches.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(2, gt * gh * gw, -1)
    assert torch.equal(model.unpatchify(patches), x)


def test_forward_shape_and_zero_start():
    model = tiny()
    x = torch.randn(3, 3, 4, 16, 16)
    out = model(x, torch.rand(3), torch.tensor([0, 1, model.null_label]))
    assert out.shape == x.shape
    assert out.abs().max() == 0  # zero-initialised output layer


def test_overfits_one_batch():
    model = tiny()
    x0, y = MovingShapes(4, 16).batch(4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    torch.manual_seed(1)
    first = None
    for _ in range(150):
        loss = loss_fn(model, x0, y)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


@pytest.mark.parametrize("guidance", [1.0, 2.0])
def test_sample_shape_and_range(guidance):
    model = tiny().eval()
    out = sample(model, torch.tensor([0, 1, 2]), steps=3, guidance=guidance,
                 generator=torch.Generator().manual_seed(0))
    assert out.shape == (3, 3, 4, 16, 16)
    assert out.min() >= -1 and out.max() <= 1


def test_writes_gif_and_sheet(tmp_path):
    videos = to_uint8(MovingShapes(4, 16).batch(2)[0])
    save_gif(videos, str(tmp_path / "a.gif"))
    save_sheet(videos, str(tmp_path / "a.png"))
    from PIL import Image

    gif = Image.open(tmp_path / "a.gif")
    assert gif.n_frames == 4 and gif.size == (2 * 16 * 4, 16 * 4)
    assert Image.open(tmp_path / "a.png").size == (4 * 16 * 4, 2 * 16 * 4)
