# GenWildSplat: Generalizable Sparse-View 3D Reconstruction from Unconstrained Images

[![Project Website](https://img.shields.io/badge/GenWildSplat-Website-4CAF50?logo=googlechrome&logoColor=white)](https://genwildsplat.github.io/)
[![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=b31b1b)](https://arxiv.org/abs/2604.28193)
[![Code](https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white)](https://github.com/Vinayak-VG/GenWildSplat)

[Vinayak Gupta](https://vinayak-vg.github.io/), [Chih-Hao Lin](https://chih-hao-lin.github.io/), [Shenlong Wang](https://shenlong.web.illinois.edu/), [Anand Bhattad](https://anandbhattad.github.io/), [Jia-Bin Huang](https://jbhuang0604.github.io/)

CVPR 2026

## Overview

GenWildSplat is a feed-forward method for sparse-view 3D reconstruction from unconstrained "in-the-wild" images. From 2–6 unposed images with varying appearance and transient occluders, it produces a 3D Gaussian splat in roughly 3 seconds on a single A6000 GPU. The model jointly predicts camera poses, depth, and per-Gaussian parameters; a lightweight latent appearance encoder modulates view-dependent appearance while keeping geometry consistent, and a segmentation pathway suppresses transient objects. The method is built on top of [AnySplat](https://github.com/OpenRobotLab/AnySplat) with a VGGT backbone.

## Installation

Tested on Python 3.10, PyTorch 2.2.0, CUDA 12.1.

```bash
git clone https://github.com/Vinayak-VG/GenWildSplat.git
cd GenWildSplat

conda create -y -n genwildsplat python=3.10
conda activate genwildsplat
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Checkpoints

Download both files from this Google Drive link: **[https://drive.google.com/](https://drive.google.com/)**

The drive contains two checkpoints:
- `model.safetensors` — the GenWildSplat model weights
- `yolov8x-seg.pt` — the YOLOv8 segmentation weights used to mask transient objects

Place both files under [checkpoints/](checkpoints/) (alongside the existing `config.json`):

```
checkpoints/
├── config.json
├── model.safetensors
└── yolov8x-seg.pt
```

An example scene is provided at [examples/Oidor_Chapel](examples/Oidor_Chapel/).

## Running on Your Own Images

### 1. Organize the scene

Lay your images out as:

```
<scene_folder>/
└── images/
    ├── img_001.jpg
    ├── img_002.jpg
    └── ...
```

### 2. Generate transient-object masks

```bash
python3 create_masks.py
```

This writes a `<scene_folder>/masks/` directory next to `images/`. Tune the `--conf` flag (default `0.1`) inside `create_masks.py` to control how aggressively transient objects are suppressed — lower confidence masks more, higher confidence masks less.

### 3. Run inference

Use either of the eval scripts below. Both expect the `images/` + `masks/` layout produced above.

## Evaluation

The two evaluation scripts in [eval_script.sh](eval_script.sh) cover the two main use cases. Both load the same checkpoint; pick the one that matches what you want to produce.

### 1. Render an interpolated novel-view video

Walks the predicted camera trajectory and writes RGB + depth videos (`.mp4` and `.gif`) under `<output_path>/video/`. The first 6 images (sorted naturally) are used as context views.

```bash
python src/eval_nvs_video.py \
  --data_dir    examples/Oidor_Chapel \
  --output_path eval_outputs/Oidor_Chapel \
  --ckpt_path   checkpoints/checkpoint.ckpt
```

### 2. Render & score target views

Splits the input into 6 context views + the rest as target views, renders the targets from the predicted Gaussian splat, and reports PSNR / SSIM / LPIPS. Outputs go to `<output_path>/nvs/{gt,pred}/`.

```bash
python src/eval_nvs_tgt.py \
  --data_dir    examples/Oidor_Chapel \
  --output_path eval_outputs/Oidor_Chapel \
  --ckpt_path   checkpoints/checkpoint.ckpt
```

You can also run both in sequence via:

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
- [x] Interpolation video rendering script
- [x] Target-view rendering with PSNR / SSIM / LPIPS
- [x] Pretrained checkpoint
- [x] Codebase cleanup
- [ ] Public release of training code with reproducible recipes & dataset prep scripts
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

Built on top of [AnySplat](https://github.com/OpenRobotLab/AnySplat) and [VGGT](https://github.com/facebookresearch/vggt). Thanks also to [NoPoSplat](https://github.com/cvg/NoPoSplat), [CUT3R](https://github.com/CUT3R/CUT3R), and [gsplat](https://github.com/nerfstudio-project/gsplat).
