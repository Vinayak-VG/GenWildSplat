"""Render the held-out target views of a scene and report PSNR / SSIM / LPIPS."""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from src.misc.image_io import save_image
from src.model.decoder.decoder_splatting_cuda import DecoderSplattingCUDACfg
from src.model.encoder.anysplat import EncoderAnySplatCfg
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.model.anysplat import AnySplat
from src.utils.image import process_image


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
    parser.add_argument('--refine', dest='refine', action='store_true', help='Run SyncFix refinement on the rendered target views (default).')
    parser.add_argument('--no_refine', dest='refine', action='store_false', help='Skip SyncFix refinement.')
    parser.set_defaults(refine=True)
    parser.add_argument('--syncfix_ckpt', type=str, default='SyncFix/checkpoint', help='Path to SyncFix model checkpoint dir.')
    parser.add_argument('--syncfix_n_per_pass', type=int, default=3, help='SyncFix --n_per_pass.')
    parser.add_argument('--syncfix_ref_size', type=int, default=5, help='SyncFix --ref_size.')
    return parser.parse_args()


def run_syncfix_tgt(args, pred_dir, ref_dir, refined_dir):
    """Invoke SyncFix/inference.py on the rendered target views (always reference-based)."""
    import subprocess
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(repo_root, "SyncFix", "inference.py")
    # Pass absolute paths so the SyncFix subprocess (run from any cwd) can find them.
    pred_dir = os.path.abspath(pred_dir)
    ref_dir = os.path.abspath(ref_dir)
    refined_dir = os.path.abspath(refined_dir)
    syncfix_ckpt = args.syncfix_ckpt if not os.path.exists(args.syncfix_ckpt) else os.path.abspath(args.syncfix_ckpt)
    cmd = [
        "python", script,
        "--input_image", pred_dir,
        "--ref_image", ref_dir,
        "--model_path", syncfix_ckpt,
        "--output_dir", refined_dir,
        "--n_per_pass", str(args.syncfix_n_per_pass),
        "--ref_size", str(args.syncfix_ref_size),
    ]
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

    if not missing and not unexpected:
        print("✅ All weights loaded correctly")
    else:
        print("⚠️ Some mismatch in weights")
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    
    os.makedirs(args.output_path, exist_ok=True)

    # Load images and transient masks; files starting with "_" are sorted first.
    image_folder = args.data_dir
    from natsort import natsorted
    image_names = natsorted([os.path.join(image_folder, "images", f) for f in os.listdir(os.path.join(image_folder, "images")) if f.lower().endswith(('.png', '.jpg', '.jpeg'))], key=lambda x: (not os.path.basename(x).startswith('_'), x))
    mask_names = natsorted([os.path.join(image_folder, "masks", f) for f in os.listdir(os.path.join(image_folder, "masks")) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.JPG'))], key=lambda x: (not os.path.basename(x).startswith('_'), x))

    images = [process_image(img_path) for img_path in image_names]
    masks = [process_image(mask_path) for mask_path in mask_names]
    all_indices = [idx for idx, name in enumerate(image_names)]

    # The first 6 views are the context, the rest are held-out targets.
    ctx_indices = all_indices[:6]
    tgt_indices = all_indices[6:]

    ctx_images = torch.stack([images[i] for i in ctx_indices], dim=0).unsqueeze(0).to(device)
    tgt_images = torch.stack([images[i] for i in tgt_indices], dim=0).unsqueeze(0).to(device)
    masks = torch.stack([masks[i] for i in ctx_indices], dim=0).unsqueeze(0).to(device)
    # [-1, 1] -> [0, 1]
    ctx_images = (ctx_images+1)*0.5
    tgt_images = (tgt_images+1)*0.5
    b, v, _, h, w = tgt_images.shape

    # Predict Gaussians from the context views, lit with the target views' appearance.
    with torch.no_grad():
        encoder_output = model.encoder(
            ctx_images,
            global_step=30000,
            visualization_dump={},
            target_lgt_info=tgt_images,
            interpolate_latent=False,
            context_images_orig=masks
        )
    gaussians, pred_context_pose = encoder_output.gaussians, encoder_output.pred_context_pose

    # Estimate context + target cameras jointly with the frozen VGGT copy.
    num_context_view = ctx_images.shape[1]
    vggt_input_image = torch.cat((ctx_images, tgt_images), dim=1).to(torch.bfloat16)
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=False, dtype=torch.bfloat16):
        aggregated_tokens_list, _, _, _ = model.encoder.distill_aggregator(vggt_input_image, intermediate_layer_idx=model.encoder.cfg.intermediate_layer_idx, target_lgt_info=tgt_images)
    with torch.cuda.amp.autocast(enabled=False, dtype=torch.bfloat16):
        fp32_tokens = [token.float() for token in aggregated_tokens_list]
        pred_all_pose_enc = model.encoder.distill_camera_head(fp32_tokens)[-1]
        pred_all_extrinsic, pred_all_intrinsic = pose_encoding_to_extri_intri(pred_all_pose_enc, vggt_input_image.shape[-2:])
    extrinsic_padding = torch.tensor([0, 0, 0, 1], device=pred_all_extrinsic.device, dtype=pred_all_extrinsic.dtype).view(1, 1, 1, 4).repeat(b, vggt_input_image.shape[1], 1, 1)
    pred_all_extrinsic = torch.cat([pred_all_extrinsic, extrinsic_padding], dim=2).inverse()

    # Normalize the intrinsics by image size.
    pred_all_intrinsic[:, :, 0] = pred_all_intrinsic[:, :, 0] / w
    pred_all_intrinsic[:, :, 1] = pred_all_intrinsic[:, :, 1] / h
    pred_all_context_extrinsic, pred_all_target_extrinsic = pred_all_extrinsic[:, :num_context_view], pred_all_extrinsic[:, num_context_view:]
    pred_all_context_intrinsic, pred_all_target_intrinsic = pred_all_intrinsic[:, :num_context_view], pred_all_intrinsic[:, num_context_view:]

    scale_factor = pred_context_pose['extrinsic'][:, :, :3, 3].mean() / pred_all_context_extrinsic[:, :, :3, 3].mean()
    scale_factor = 1.00
    pred_all_target_extrinsic[..., :3, 3] = pred_all_target_extrinsic[..., :3, 3] * scale_factor
    pred_all_context_extrinsic[..., :3, 3] = pred_all_context_extrinsic[..., :3, 3] * scale_factor

    output = model.decoder.forward(
        gaussians,
        pred_all_target_extrinsic,
        pred_all_target_intrinsic.float(),
        torch.ones(1, v, device=device) * 0.01,
        torch.ones(1, v, device=device) * 100,
        (h, w)
    )

    output_path_with_filename = os.path.join(args.output_path, "nvs")
    save_path = output_path_with_filename

    os.makedirs(os.path.join(save_path, "gt"), exist_ok=True)
    os.makedirs(os.path.join(save_path, "pred"), exist_ok=True)

    # Save using original image names
    for img_path, gt_image, pred_image in zip(
        [image_names[i] for i in tgt_indices],
        tgt_images[0],
        output.color[0]
    ):
        base_name = os.path.basename(img_path)  # e.g., "IMG_1234.png"
        base_name_noext = os.path.splitext(base_name)[0]
        save_image(gt_image, os.path.join(save_path, "gt", f"{base_name_noext}.jpg"))
        save_image(pred_image, os.path.join(save_path, "pred", f"{base_name_noext}.jpg"))

    # compute metrics
    psnr, ssim, lpips = compute_metrics(output.color[0], tgt_images[0])
    print(f"PSNR: {psnr.mean():.2f}, SSIM: {ssim.mean():.3f}, LPIPS: {lpips.mean():.3f}")

    if args.refine:
        import shutil, gc
        pred_dir = os.path.join(save_path, "pred")
        ref_dir = os.path.join(args.data_dir, "images")
        refined_dir = os.path.join(args.output_path, "refined_tgt")
        # Free AnySplat GPU memory before launching the SyncFix subprocess —
        # otherwise SyncFix's VAE encode OOMs on the leftover GPU allocation.
        del model, gaussians, encoder_output, output, pred_context_pose
        del aggregated_tokens_list, fp32_tokens, pred_all_pose_enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        run_syncfix_tgt(args, pred_dir, ref_dir, refined_dir)

        # Keep only the refined views; drop the intermediate gt/pred dirs.
        final_dir = os.path.join(args.output_path, "target_views")
        if os.path.exists(final_dir):
            shutil.rmtree(final_dir)
        shutil.move(refined_dir, final_dir)
        shutil.rmtree(save_path, ignore_errors=True)
        print(f"Final refined views: {final_dir}")


if __name__ == "__main__":
    args = setup_args()
    evaluate(args)

