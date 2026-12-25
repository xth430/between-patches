<div align="center">

<h2>Revisiting Rotary Frequencies for Multi-View Attention</h2>

[Tianhan Xu](https://xth430.github.io/)<sup>1</sup> &nbsp; [Tatsuya Harada](https://www.mi.t.u-tokyo.ac.jp/harada/)<sup>1,2</sup>
<br><sup>1</sup>The University of Tokyo &nbsp; <sup>2</sup>RIKEN

[![arXiv](https://img.shields.io/badge/arXiv-2612.00223-b31b1b)](https://arxiv.org/abs/2612.00223)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb)](https://xth430.github.io/between-patches/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffcf40)](https://huggingface.co/tianhanxu/between-patches)

<img src="assets/teaser.png" width="100%" alt="Keys sit on patch centers in 2D attention, but fall between them when projected from another view">

</div>

Many multi-view RoPEs encode where a key from one view projects into another, but take their rotary frequencies from 2D
image models. In 2D, every key sits on a patch center, so a period shorter than two patches only aliases to a longer
one. Keys projected from another view land between patch centers, and there short periods do carry information. We keep
the number of frequencies but spread them down to half a patch, with no new parameters.

Novel view synthesis on RealEstate10K with 2 input views (80k steps, mean of 3 seeds). The baseline is
[WorldRoPE](https://github.com/mjmjeong/WorldRoPE), a RoPE for multi-view transformers:

| | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| WorldRoPE | 26.69 | .8444 | .0732 |
| **Ours** | **26.94** | **.8513** | **.0704** |

## Method

| `--method` | Periods along each image axis (px) | Source-patch footprint |
|---|---|---|
| `worldrope` | 3425, 1874, 1025, 561, 307, 168, 92, 50 | on |
| `harmonic` (ours) | 1182, 523, 231, 102, 45, 20, **8, 4** | off |

Images are 256 px and patches 8 px. The 8 and 4 px periods are the first two harmonics of the patch grid: they turn by
whole rotations from one patch center to the next, so they only act on positions between centers. WorldRoPE's footprint
averages each key's encoding over its source patch. This weakens short periods the most, so we turn it off.

The code is the WorldRoPE release (`3fc6e93`) with our method added in a single
commit. The periods are defined in [`pos_enc/patch_harmonic.py`](pos_enc/patch_harmonic.py) and can be used in other
models:

```python
from pos_enc.patch_harmonic import PERIODS_PX, uv_frequencies

freqs = uv_frequencies(PERIODS_PX, patch_px=8)   # radians per patch
angles = (u_px / 8)[..., None] * freqs           # u_px: projected positions in pixels
```

## Training and evaluation

Set up the environment and data as described in [README_WorldRoPE.md](README_WorldRoPE.md).

```bash
# train on 2 GPUs, 8 scenes each
bash scripts/nvs.sh --method harmonic --seed 1 --gpus 0,1 --batch 8 \
    --data-root /path/to/re10k --output-dir runs/harmonic

# download our weights and evaluate
hf download tianhanxu/between-patches --local-dir checkpoints
bash scripts/nvs.sh --method harmonic --gpus 0 --test --checkpoint checkpoints/harmonic/model.pt \
    --data-root /path/to/re10k --output-dir results/harmonic
```

The paper uses seeds 1, 2 and 3. Use `--method worldrope` for the baseline. The [weights](https://huggingface.co/tianhanxu/between-patches)
are the seed 1 models, which give a PSNR of 26.93 (`harmonic`) and 26.70 (`worldrope`).

This repository covers the main method on WorldRoPE. Our RayRoPE, URoPE and two-view depth experiments are not included;
for RayRoPE we used periods of 1182, 223.5, 42.27 and 8 px.

## Citation

```bibtex
@article{xu2026revisiting,
  title     = {Revisiting Rotary Frequencies for Multi-View Attention},
  author    = {Xu, Tianhan and Harada, Tatsuya},
  journal   = {arXiv preprint arXiv:2612.00223},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [WorldRoPE](https://github.com/mjmjeong/WorldRoPE) and is released under the same
[Apache-2.0 license](LICENSE). Third-party notices are in [licenses](licenses/).
