# GenWildSplat: Generalizable Sparse-View 3D Reconstruction from Unconstrained Images

[![Project Website](https://img.shields.io/badge/GenWildSplat-Website-4CAF50?logo=googlechrome&logoColor=white)](https://genwildsplat.github.io/)
[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=b31b1b)](https://arxiv.org/abs/2604.28193)
[![Code](https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white)](https://github.com/Vinayak-VG/GenWildSplat)

[Vinayak Gupta](https://vinayak-vg.github.io/), [Chih-Hao Lin](https://chih-hao-lin.github.io/), [Shenlong Wang](https://shenlong.web.illinois.edu/), [Anand Bhattad](https://anandbhattad.github.io/), [Jia-Bin Huang](https://jbhuang0604.github.io/)

CVPR 2026

## Overview

GenWildSplat is a feed-forward method for sparse-view 3D reconstruction from unconstrained "in-the-wild" images. From 2–6 unposed images with varying appearance and transient occluders, it produces a 3D Gaussian splat in roughly 3 seconds on a single A6000 GPU. The model jointly predicts camera poses, depth, and per-Gaussian parameters; a lightweight latent appearance encoder modulates view-dependent appearance while keeping geometry consistent, and a segmentation pathway suppresses transient objects. Renderings are then refined with [SyncFix](https://github.com/Deming77/SyncFix) for multi-view consistency. The method is built on top of [AnySplat](https://github.com/InternRobotics/AnySplat) with a VGGT backbone.

## Installation

Tested on Python 3.10, PyTorch 2.4.0, CUDA 12.4. Other PyTorch / CUDA versions may work, but you'll need to swap the `gsplat` and `torch_scatter` wheels accordingly.

### 1. Create the environment

```bash
git clone https://github.com/Vinayak-VG/GenWildSplat.git
cd GenWildSplat

conda create -y -n genwildsplat python=3.10
conda activate genwildsplat
```

### 2. Install GCC ≥ 9 (skip if your system already has it)

`gsplat` falls back to JIT compilation, which needs GCC 9+. The easiest fix is a self-contained conda gcc:

```bash
conda install -c conda-forge -y gxx_linux-64=11 gcc_linux-64=11
```

Then point PyTorch's extension builder at it (add to your shell rc or [eval_script.sh](eval_script.sh)):

```bash
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
```

### 3. Install PyTorch + Python deps

```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt --find-links https://data.pyg.org/whl/torch-2.4.0+cu124.html
```

The `--find-links` flag is required so pip pulls the prebuilt `torch_scatter+pt24cu124` wheel from PyG instead of trying to compile from source.

### 4. Install SyncFix as a local package (no extra deps)

```bash
pip install -e SyncFix --no-deps
```

The `--no-deps` flag is critical — it makes `syncfix` importable without touching any of the carefully pinned versions from `requirements.txt`.

## Checkpoints

### GenWildSplat checkpoint

Download from these Google Drive links:
- **[Main checkpoint](https://drive.google.com/file/d/1LNK4_NqZOjGw4OKt3cLrsRW0tH-pfnov/view?usp=sharing)** — contains `model.safetensors` (GenWildSplat weights) and `yolov8x-seg.pt` (YOLOv8 segmentation weights for transient-object masking)
- **[Latent model](https://drive.google.com/file/d/1bb4Up7SNZ9lBTku4LGAJe49wE4bEVlBo/view)** — `latent_model.pth.tar` (lighting/appearance latent UNet init weights, used at training time)

Place all three files under [checkpoint/](checkpoint/) (alongside the existing `config.json`):

```
checkpoint/
├── config.json
├── model.safetensors
├── yolov8x-seg.pt
└── latent_model.pth.tar
```

> `latent_model.pth.tar` is only strictly required for training — at inference time its weights are overwritten by `model.safetensors`. If you skip it the encoder will print a one-line notice and continue.

### SyncFix checkpoint

The diffusion-based refinement step needs the SyncFix model weights. Download them from SyncFix's [Google Drive folder](https://drive.google.com/drive/folders/1RWGIQig_rUqH8xJXpdIjiUNOKAX1A4qE?usp=sharing) and place the contents under [SyncFix/checkpoint/](SyncFix/checkpoint/) (create the folder if it doesn't exist):

```
SyncFix/checkpoint/
├── config.yaml
└── model.safetensors
```

> The eval scripts default to `--syncfix_ckpt SyncFix/checkpoint`. Without these weights the refinement step will fail; pass `--no_refine` to skip it (raw AnySplat output only).

An example scene is provided at [examples/Oidor_Chapel](examples/Oidor_Chapel/).

## Running on Your Own Images

### 1. Organize the scene

```
<scene_folder>/
└── images/
    ├── img_001.jpg
    ├── img_002.jpg
    └── ...
```

### 2. Generate transient-object masks

```bash
python3 create_masks.py --scene_dir <scene_folder>
```

This writes a `<scene_folder>/masks/` directory next to `images/`. Without `--scene_dir` it runs on the example scene. Tune the `--conf` flag (default `0.01`) to control how aggressively transient objects are suppressed — lower confidence masks more, higher confidence masks less.

### 3. Run inference

Use either of the eval scripts below. Both expect the `images/` + `masks/` layout from step 1.

## Evaluation

The two evaluation scripts in [eval_script.sh](eval_script.sh) cover the two main use cases. Both load the same checkpoint; pick the one that matches what you want to produce.

By default, both scripts pipe their renderings through **SyncFix** for diffusion-based refinement, using the input images as references (best multi-view consistency).

- `--no_ref` *(video script only)* — reference-free refinement. Use this if you want to **preserve the lighting/appearance** of the rendered video instead of pulling it back toward the reference images.
- `--no_refine` — skip SyncFix entirely and keep the raw AnySplat rendering.

### 1. Render an interpolated novel-view video

Walks the predicted camera trajectory and writes `<output_path>/video.mp4` (refined RGB) and `<output_path>/depth.mp4` (raw depth — never refined). The first 6 images (sorted naturally) are used as context views. All intermediate files are deleted after refinement.

```bash
# Default: refinement with reference images (best consistency)
python src/eval_nvs_video.py \
  --data_dir     examples/Oidor_Chapel \
  --output_path  eval_outputs/Oidor_Chapel \
  --ckpt_path    checkpoint/model.safetensors \
  --syncfix_ckpt SyncFix/checkpoint
```

```bash
# Reference-free refinement (preserves rendered lighting)
python src/eval_nvs_video.py \
  --data_dir     examples/Oidor_Chapel \
  --output_path  eval_outputs/Oidor_Chapel \
  --ckpt_path    checkpoint/model.safetensors \
  --syncfix_ckpt SyncFix/checkpoint \
  --no_ref
```

```bash
# No refinement — raw AnySplat output only
python src/eval_nvs_video.py \
  --data_dir     examples/Oidor_Chapel \
  --output_path  eval_outputs/Oidor_Chapel \
  --ckpt_path    checkpoint/model.safetensors \
  --no_refine
```

### 2. Render & score target views

Splits the input into 6 context views + the rest as target views, renders the targets from the predicted Gaussian splat, and reports PSNR / SSIM / LPIPS to stdout. Refined views are written to `<output_path>/target_views/`. All intermediate `gt/` and `pred/` folders are deleted after refinement.

```bash
# Default: refinement with reference images
python src/eval_nvs_tgt.py \
  --data_dir     examples/Oidor_Chapel \
  --output_path  eval_outputs/Oidor_Chapel \
  --ckpt_path    checkpoint/model.safetensors \
  --syncfix_ckpt SyncFix/checkpoint
```

```bash
# No refinement
python src/eval_nvs_tgt.py \
  --data_dir     examples/Oidor_Chapel \
  --output_path  eval_outputs/Oidor_Chapel \
  --ckpt_path    checkpoint/model.safetensors \
  --no_refine
```

You can also run both via:

```bash
bash eval_script.sh
```

<!--
## Training

Single-node training on DL3DV (see [train.sh](train.sh) for the full command line):

```bash
python src/main.py +experiment=dl3dv \
  trainer.num_nodes=1 trainer.max_steps=50000 \
  model.encoder.use_depth_cam_from_distill=true \
  model.encoder.train_latent_model=true \
  model.encoder.data_appearance=true \
  model.encoder.use_occlusions_masks=true \
  train.use_occlusions_masks=true \
  hydra.run.dir=outputs/genwildsplat/ \
  dataset.dl3dv.roots=[DL3DV-10K/DL3DV-10K-DiffRendAll]
```

For multi-node, launch the same entry point under `torchrun` with your usual `--nnodes` / `--nproc_per_node` / `--rdzv-*` flags. -->

## TODO

- [x] Code release for inference & evaluation
- [x] Interpolation video rendering script (with SyncFix refinement)
- [x] Target-view rendering with PSNR / SSIM / LPIPS
- [x] Pretrained checkpoint
- [x] Codebase cleanup
- [x] SyncFix integration (reference-based and reference-free)
- [ ] Release of training code with reproducible recipes & dataset prep scripts
- [ ] Hugging Face Spaces demo

## Citation

```
@article{gupta2026genwildsplat,
  title={Generalizable Sparse-View 3D Reconstruction from Unconstrained Images},
  author={Gupta, Vinayak and Lin, Chih-Hao and Wang, Shenlong and Bhattad, Anand and Huang, Jia-Bin},
  journal={CVPR},
  year={2026}
}
```

## Acknowledgements

Built on top of [AnySplat](https://github.com/InternRobotics/AnySplat), [VGGT](https://github.com/facebookresearch/vggt), and [SyncFix](https://github.com/Deming77/SyncFix). Thanks also to [NoPoSplat](https://github.com/cvg/NoPoSplat), [CUT3R](https://github.com/CUT3R/CUT3R), and [gsplat](https://github.com/nerfstudio-project/gsplat).
