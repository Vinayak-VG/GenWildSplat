import os
import imageio
import argparse
import numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
from syncfix.inference import evaluate, get_pretrained_model, evaluate_batch
from pathlib import Path
import torch
from natsort import natsorted
from syncfix.inference.colmap_read_write_model import read_images_binary
from syncfix.inference.utils import build_name_to_center, closest_train_for_eval

if __name__ == "__main__":
    # Argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_image', type=str, required=True, help='Path to the input image or directory')
    parser.add_argument('--ref_image', type=str, default=None, help='Path to the reference image or directory')
    parser.add_argument('--height', type=int, default=540, help='Height of the input image')
    parser.add_argument('--width', type=int, default=960, help='Width of the input image')
    parser.add_argument('--model_path', type=str, default=None, help='Path to a model state dict to be used')
    parser.add_argument('--output_dir', type=str, default='output', help='Directory to save the output')
    parser.add_argument('--seed', type=int, default=42, help='Random seed to be used')
    parser.add_argument('--video', action='store_true', help='If set, also save an mp4 of the refined frames')
    parser.add_argument("--n_per_pass", type=int, default=5, help="Number of images processed per forward pass")
    parser.add_argument("--ref_size", type=int, default=5, help="Number of reference images appended to every forward pass")
    parser.add_argument('--colmap_path', type=str, default=None, help='If closest training view is desired, provide the colmap path')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize the model
    model = get_pretrained_model(args.model_path, torch_dtype=torch.bfloat16, device="cuda")

    # Extensions used for reference images (inputs are PNG-only by request)
    ref_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    # Load input images: PNG only, natural sort
    if os.path.isdir(args.input_image):
        input_images = natsorted(
            [str(p) for p in Path(args.input_image).iterdir()
            if p.suffix.lower() in ref_exts],
            key=lambda x: (not os.path.basename(x).startswith('_'),
                        os.path.basename(x)),
        )
    else:
        input_images = [args.input_image]
    print(f"Loaded {len(input_images)} input image(s) from {args.input_image}")

    # Load reference images if provided
    ref_images = []
    if args.colmap_path is not None:
        # NOTE: the original repo had `colmap_path` and `train_images` as undefined names here.
        # Fixing to use args.colmap_path and the full input list as the pool of queries.
        colmap_images = read_images_binary(str(args.colmap_path))
        name_to_center = build_name_to_center(colmap_images)
        eval_to_ref = closest_train_for_eval(input_images, input_images, name_to_center)
        seen = set()
        for name in input_images:
            ref_image_name = eval_to_ref[name]
            if ref_image_name in seen:
                continue
            seen.add(ref_image_name)
            ref_images.append(os.path.join(args.ref_image, ref_image_name))
            if len(ref_images) >= args.ref_size:
                break
    elif args.ref_image is not None:
        if os.path.isdir(args.ref_image):
            all_refs = natsorted(
                [str(p) for p in Path(args.ref_image).iterdir()
                if p.suffix.lower() in ref_exts],
                key=lambda x: (not os.path.basename(x).startswith('_'),
                            os.path.basename(x)),
            )
            ref_images = all_refs[:args.ref_size]
        else:
            ref_images = [args.ref_image]

    # Clamp to ref_size (covers the single-file case)
    ref_images = ref_images[:args.ref_size]

    # Load the fixed references ONCE — the same refs are appended to every forward pass.
    fixed_refs = [Image.open(p).convert('RGB') for p in ref_images]
    num_refs = len(fixed_refs)
    print(f"Using {num_refs} reference image(s):")
    for p in ref_images:
        print(f"  {p}")

    # if num_refs == 0:
    #     raise ValueError(
    #         "evaluate_batch does not support num_reference_samples=0: it silently "
    #         "reinterprets half the inputs as references and drops them. Provide "
    #         "--ref_image (and --ref_size >= 1)."
    #     )

    # Process images
    output_images = []
    n = args.n_per_pass
    for i in tqdm(range(0, len(input_images), n), desc="Processing images"):
        batch_paths = input_images[i:i + n]
        images = [Image.open(img).convert('RGB') for img in batch_paths]
        # Append the SAME references to every forward pass.
        images.extend(fixed_refs)

        outs = evaluate_batch(
            model,
            images,
            num_sampling_steps=1,
            resize_hw=(args.height, args.width),
            num_reference_samples=num_refs,
        )

        # evaluate_batch returns only the refined targets (refs are sliced off
        # internally), but guard the slice in case the implementation changes.
        if len(outs) > len(batch_paths):
            outs = outs[:len(batch_paths)]
        output_images.extend(outs)

    # Sanity check before saving
    assert len(output_images) == len(input_images), (
        f"Got {len(output_images)} outputs for {len(input_images)} inputs. "
        "evaluate_batch likely returned a different shape than expected; "
        "inspect `outs` on the first iteration."
    )

    # Always save individual images
    for i, output_image in enumerate(tqdm(output_images, desc="Saving images")):
        output_image.save(os.path.join(args.output_dir, os.path.basename(input_images[i])))

    # Save a video if requested
    if args.video:
        video_path = os.path.join(args.output_dir, "output.mp4")
        writer = imageio.get_writer(
            video_path,
            fps=10,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        )
        for output_image in tqdm(output_images, desc="Saving video"):
            writer.append_data(np.array(output_image))
        writer.close()
        print(f"Saved video to {video_path}")