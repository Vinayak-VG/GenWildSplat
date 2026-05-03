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
    # SyncFix refinement
    parser.add_argument('--refine', dest='refine', action='store_true', help='Run SyncFix refinement on the rendered video (default).')
    parser.add_argument('--no_refine', dest='refine', action='store_false', help='Skip SyncFix refinement.')
    parser.set_defaults(refine=True)
    parser.add_argument('--use_ref', dest='use_ref', action='store_true', help='Use reference images for refinement (default).')
    parser.add_argument('--no_ref', dest='use_ref', action='store_false', help='Run reference-free refinement.')
    parser.set_defaults(use_ref=True)
    parser.add_argument('--syncfix_ckpt', type=str, default='SyncFix/checkpoint', help='Path to SyncFix model checkpoint dir.')
    parser.add_argument('--syncfix_n_per_pass', type=int, default=5, help='SyncFix --n_per_pass.')
    parser.add_argument('--syncfix_ref_size', type=int, default=6, help='SyncFix --ref_size (only used with --use_ref).')
    return parser.parse_args()


def extract_frames(video_path, frames_dir):
    """Dump every frame of an mp4 to PNGs under frames_dir/."""
    os.makedirs(frames_dir, exist_ok=True)
    clip = VideoFileClip(video_path)
    for i, frame in enumerate(clip.iter_frames()):
        Image.fromarray(frame).save(os.path.join(frames_dir, f"{i:04d}.png"))
    clip.close()


def run_syncfix_video(args, frames_dir, ref_dir, refined_dir):
    """Invoke SyncFix/inference_video.py on a folder of rendered frames."""
    import subprocess
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(repo_root, "SyncFix", "inference_video.py")
    # Pass absolute paths so the SyncFix subprocess (run from any cwd) can find them.
    frames_dir = os.path.abspath(frames_dir)
    ref_dir = os.path.abspath(ref_dir)
    refined_dir = os.path.abspath(refined_dir)
    syncfix_ckpt = args.syncfix_ckpt if not os.path.exists(args.syncfix_ckpt) else os.path.abspath(args.syncfix_ckpt)
    cmd = [
        "python", script,
        "--input_image", frames_dir,
        "--model_path", syncfix_ckpt,
        "--output_dir", refined_dir,
        "--n_per_pass", str(args.syncfix_n_per_pass),
        "--video",
    ]
    if args.use_ref:
        cmd += ["--ref_image", ref_dir, "--ref_size", str(args.syncfix_ref_size)]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.path.join(repo_root, "SyncFix", "src") + os.pathsep + env.get("PYTHONPATH", "")
    print(f"Running SyncFix refinement: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=repo_root, env=env)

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

    if args.refine:
        import shutil, gc
        frames_dir = os.path.join(output_path_with_filename, "interpolate")
        refined_dir = os.path.join(args.output_path, "refined_video")
        extract_frames(os.path.join(output_path_with_filename, "rgb.mp4"), frames_dir)
        ref_dir = os.path.join(args.data_dir, "images")
        # Free AnySplat GPU memory before launching the SyncFix subprocess —
        # otherwise SyncFix's VAE encode OOMs on the leftover ~40 GB.
        del model, gaussians, encoder_output, pred_context_pose
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        run_syncfix_video(args, frames_dir, ref_dir, refined_dir)

        # Keep only the refined RGB video and the (unrefined) depth video.
        final_video = os.path.join(args.output_path, "video.mp4")
        final_depth = os.path.join(args.output_path, "depth.mp4")
        shutil.move(os.path.join(refined_dir, "output.mp4"), final_video)
        shutil.move(os.path.join(output_path_with_filename, "depth.mp4"), final_depth)
        shutil.rmtree(output_path_with_filename, ignore_errors=True)
        shutil.rmtree(refined_dir, ignore_errors=True)
        print(f"Final outputs: {final_video}, {final_depth}")

if __name__ == "__main__":
    args = setup_args()
    evaluate(args)

