from PIL import Image
import numpy as np
import os
import random

def get_all_images_from_bank(bank_root):
    """Collect all valid image file paths recursively from bank_root."""
    valid_exts = {'.png', '.jpg', '.jpeg'}
    all_imgs = []
    for root, _, files in os.walk(bank_root):
        for f in files:
            if os.path.splitext(f.lower())[1] in valid_exts:
                all_imgs.append(os.path.join(root, f))
    return all_imgs


def blend_objects_single_image(
    bg_path, output_dir, bank_root,
    min_area=500, max_area_ratio=0.1,
    ground_fraction=0.3, max_mask_percentage_range=(5, 10)
):
    """
    Blend objects from bank_root onto a single background image.
    Saves the blended image and mask, returns their paths.
    """
    # --- Setup ---
    object_bank_paths = get_all_images_from_bank(bank_root)
    if not object_bank_paths:
        raise ValueError(f"No valid images found in bank_root: {bank_root}")

    os.makedirs(output_dir, exist_ok=True)

    # --- File naming ---
    base_name = os.path.splitext(os.path.basename(bg_path))[0]
    rand_idx = random.randint(1000, 9999)  # random 4-digit suffix
    output_path = os.path.join(output_dir, f"{base_name}_occluded_{rand_idx}.png")
    mask_output_path = os.path.join(output_dir, f"{base_name}_mask_{rand_idx}.png")

    # --- Load background ---
    bg = Image.open(bg_path).convert("RGB")
    W, H = bg.size
    bg_area = W * H
    mask = np.zeros((H, W), dtype=np.uint8)

    max_mask_percentage = random.uniform(*max_mask_percentage_range)
    # print(f"Max mask %: {max_mask_percentage:.2f}%")
    current_mask_percentage = 0
    attempts = 0
    max_attempts = 100

    # --- Blending loop ---
    while current_mask_percentage < max_mask_percentage and attempts < max_attempts:
        obj_path = random.choice(object_bank_paths)
        obj = Image.open(obj_path).convert("RGBA")
        obj_w, obj_h = obj.size
        obj_area = obj_w * obj_h

        # Compute scaling factor
        scale_min = (min_area / obj_area) ** 0.5
        scale_max = (max_area_ratio * bg_area / obj_area) ** 0.5
        if scale_min > scale_max:
            scale_min, scale_max = 0.2, 0.5
        scale_factor = random.uniform(scale_min, scale_max)

        new_w = max(1, int(obj_w * scale_factor))
        new_h = max(1, int(obj_h * scale_factor))
        obj = obj.resize((new_w, new_h), resample=Image.BICUBIC)

        # Placement restricted to bottom area
        ground_start = int(H * (1 - ground_fraction))
        x = random.randint(0, max(W - new_w, 0))
        y = random.randint(ground_start, max(H - new_h, ground_start))

        # Crop if object goes out of bounds
        if x + new_w > W or y + new_h > H:
            new_w = min(new_w, W - x)
            new_h = min(new_h, H - y)
            obj = obj.crop((0, 0, new_w, new_h))

        # Alpha mask
        alpha = np.array(obj.split()[-1])
        alpha_bin = (alpha > 0).astype(np.uint8)

        sub_mask = mask[y:y + new_h, x:x + new_w]
        if np.any(sub_mask & alpha_bin):
            attempts += 1
            continue

        # Paste object
        bg.paste(obj, (x, y), obj)
        mask[y:y + new_h, x:x + new_w] |= alpha_bin

        current_mask_percentage = (np.count_nonzero(mask) / bg_area) * 100
        attempts += 1

    # --- Save output ---
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    bg.save(output_path)
    mask_img.save(mask_output_path)
    # print(f"✅ Saved blended image: {output_path}")
    # print(f"✅ Saved mask: {mask_output_path} | Coverage: {current_mask_percentage:.2f}%")

    return output_path, mask_output_path


# ============================
# Example Usage
# ============================
if __name__ == "__main__":
    blended_path, mask_path = blend_objects_single_image(
        bg_path="/fs/vulcan-scratch/vinayakg/AnySplat/test/diffusion-renderer-1/frame_00001.png",
        output_dir="/fs/vulcan-scratch/vinayakg/AnySplat/test/a",
        bank_root="/fs/vulcan-scratch/vinayakg/AnySplat/occlusion-modelling/val2017_sam_bank"
    )

    print("Returned paths:")
    print("Image:", blended_path)
    print("Mask:", mask_path)