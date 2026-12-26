# open-source-video-gen-ai

A small video generation model built and trained from scratch, fully open source (MIT).
No pretrained weights and no code copied from other projects.

## What this is, and what it is not

This is a working video diffusion model you can train yourself. It learns to
generate short, low-resolution clips of a coloured shape moving around the frame,
and you choose which shape.

It is not a text-to-video model and it does not produce real-world video. Models
such as Wan, HunyuanVideo or LTX have billions of parameters, a video VAE, a text
encoder, and are trained on large GPU clusters. This repo uses the same core
recipe at a size one person can train and understand.

## How it works

| Part | Choice |
|---|---|
| Model | Diffusion transformer (DiT) over space-time patches |
| Conditioning | Noise level and class label, through adaLN-Zero |
| Objective | Flow matching (predict the velocity from noise to data) |
| Sampler | Euler steps with classifier-free guidance |
| Data | "Moving shapes", generated on the fly, or your own clips as `.npz` |

Not implemented yet: video VAE (the model works directly on pixels), text
conditioning, real video datasets.

## Quick start

```bash
pip install -e ".[dev]"
pytest                      # 8 tests

# Train (generates its own training clips)
python -m osvideo.train --preset micro --steps 8000 --batch-size 32 --out out

# Generate one clip per shape, as an animated GIF plus a PNG of all frames
python -m osvideo.sample --ckpt out/ckpt.pt --out out/sample.gif --sheet out/sample.png

# Generate four clips of one shape
python -m osvideo.sample --ckpt out/ckpt.pt --label circle --n 4 --out out/circle.gif
```

Training uses a GPU automatically if one is present. Add `--resume` to continue a run.

To train on a free GPU, open
[`notebooks/train_moving_shapes.ipynb`](notebooks/train_moving_shapes.ipynb) in Colab or Kaggle.

## Model sizes

| Preset | Parameters | Clip | Where to train |
|---|---|---|---|
| `micro` | ~1.3M | 4 frames, 16x16 | CPU |
| `tiny` | ~1.3M | 8 frames, 32x32 | CPU (slow) or any GPU |
| `small` | ~23M | 16 frames, 64x64 | One Colab or Kaggle GPU |

## Status

Tested on CPU only.

- Unit tests pass.
- Correctness check: a model trained on three fixed clips regenerates them from
  pure noise, so the model, the objective and the sampler agree with each other.
- General training is still short of clean results. After 8000 `micro` steps
  (about 7 minutes on 2 CPU cores) samples have a black background, one colour per
  clip and a rough blob in one area, but the shapes are fragmented and speckled.
  After 3000 `tiny` steps the samples are scattered blobs. Loss was still falling
  in both runs, so these need much longer training, which needs a GPU.
- The `small` preset and GPU training have not been run.

## Roadmap

1. Train `tiny` and `small` on a GPU until shapes are clean; publish samples.
2. Small video VAE, so the transformer works on compressed latents.
3. Real clips (for example a small human-action dataset) through the `.npz` loader.
4. Text conditioning in place of class labels.

## Licence

MIT. See [LICENSE](LICENSE).
