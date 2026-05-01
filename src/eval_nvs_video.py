import torch
from safetensors.torch import save_file

import os
from pathlib import Path
import sys
import json
import gzip
import argparse
import numpy as np
from PIL import Image
from moviepy.editor import VideoFileClip

import torch
import torch.nn as nn
import torchvision
from einops import rearrange

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from misc.image_io import save_image, save_interpolated_video
from src.utils.image import process_image

from src.model.model.anysplat import AnySplat
from safetensors.torch import load_file

from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.encoder.anysplat import EncoderAnySplatCfg
from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDACfg

from safetensors.torch import load_file


def strip_prefix(state_dict, prefix="model."):
    """Return a new dict with the prefix removed from all keys."""
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }

def setup_args():
    """Set up command-line arguments for the eval NVS script."""
    parser = argparse.ArgumentParser(description='Test AnySplat on NVS evaluation')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to NVS dataset')
    parser.add_argument('--output_path', type=str, default="outputs/nvs-local-test-set-37c", help='Path to output directory')
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file')
    return parser.parse_args()

def compute_metrics(pred_image, image):
    psnr = compute_psnr(pred_image, image)
    ssim = compute_ssim(pred_image, image)
    lpips = compute_lpips(pred_image, image)
    return psnr, ssim, lpips

def evaluate(args: argparse.Namespace):
    ckpt_path = args.ckpt_path
    config_path = os.path.join(os.path.dirname(ckpt_path), "config.json")

    with open(config_path, "r") as f:
        cfg = json.load(f)
    encoder_cfg = EncoderAnySplatCfg(**cfg["encoder_cfg"])
    decoder_cfg = DecoderSplattingCUDACfg(**cfg["decoder_cfg"])

    model = AnySplat(encoder_cfg=encoder_cfg, decoder_cfg=decoder_cfg)

    weights_path = os.path.join(os.path.dirname(ckpt_path), "model.safetensors")
    state_dict = load_file(weights_path)
    state_dict = strip_prefix(state_dict)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    if not missing and not unexpected:
        print("✅ All weights loaded correctly")
    else:
        print("⚠️ Some mismatch in weights")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    
    os.makedirs(args.output_path, exist_ok=True)

    # load images
    image_folder = args.data_dir
    from natsort import natsorted, ns
    image_names = natsorted([os.path.join(image_folder, "images", f) for f in os.listdir(os.path.join(image_folder, "images")) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG'))], key=lambda x: (not os.path.basename(x).startswith('_'), x))
    mask_names = natsorted([os.path.join(image_folder, "masks", f) for f in os.listdir(os.path.join(image_folder, "masks")) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG'))], key=lambda x: (not os.path.basename(x).startswith('_'), x))

    images = [process_image(img_path) for img_path in image_names]
    masks = [process_image(mask_path) for mask_path in mask_names]

    ctx_indices = [idx for idx, name in enumerate(image_names)]
    ctx_indices = ctx_indices[:6]

    ctx_images = torch.stack([images[i] for i in ctx_indices], dim=0).unsqueeze(0).to(device)
    masks = torch.stack([masks[i] for i in ctx_indices], dim=0).unsqueeze(0).to(device)
    ctx_images = (ctx_images+1)*0.5

    b, v, _, h, w = ctx_images.shape

    # run inference
    with torch.no_grad():
        encoder_output = model.encoder(
            ctx_images,
            global_step=30000,
            visualization_dump={},
            target_lgt_info=ctx_images,
            context_images_orig=masks,
            interpolate_latent=True,
            oth_fldr_image=ctx_images
        )

    gaussians, pred_context_pose = encoder_output.gaussians, encoder_output.pred_context_pose
    pred_all_context_extrinsic = pred_context_pose['extrinsic']
    pred_all_context_intrinsic = pred_context_pose['intrinsic']

    output_filename = f"video"
    output_path_with_filename = os.path.join(args.output_path, output_filename)

    save_interpolated_video(
        pred_all_context_extrinsic,
        pred_all_context_intrinsic,
        b, h, w,
        gaussians,
        output_path_with_filename,
        model.decoder
    )

    print(f"Saved video: {output_path_with_filename}")

    def save_gif(video_path, gif_path):
        video = VideoFileClip(video_path)
        video.write_gif(gif_path)

    save_gif(output_path_with_filename + "/rgb.mp4", output_path_with_filename + "/rgb.gif")
    save_gif(output_path_with_filename + "/depth.mp4", output_path_with_filename + "/depth.gif")

if __name__ == "__main__":
    args = setup_args()
    evaluate(args)

