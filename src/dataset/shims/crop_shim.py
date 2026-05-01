import random
import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float
from PIL import Image
from torch import Tensor
import torchvision.transforms.functional as F
import cv2

from ..types import AnyExample, AnyViews


def rescale(
    image: Float[Tensor, "3 h_in w_in"],
    shape: tuple[int, int],
) -> Float[Tensor, "3 h_out w_out"]:
    h, w = shape
    image_new = (image * 255).clip(min=0, max=255).type(torch.uint8)
    image_new = rearrange(image_new, "c h w -> h w c").detach().cpu().numpy()
    image_new = Image.fromarray(image_new)
    image_new = image_new.resize((w, h), Image.LANCZOS)
    image_new = np.array(image_new) / 255
    image_new = torch.tensor(image_new, dtype=image.dtype, device=image.device)
    return rearrange(image_new, "h w c -> c h w")

def rescale_depth(
    depth: Float[Tensor, "1 h w"],
    shape: tuple[int, int],
) -> Float[Tensor, "1 h_out w_out"]:
    h, w = shape
    depth_new = depth.detach().cpu().numpy()
    depth_new = cv2.resize(depth_new, (w,h), interpolation=cv2.INTER_NEAREST)
    depth_new = torch.from_numpy(depth_new).to(depth.device)
    return depth_new
    
def center_crop(
    images: Float[Tensor, "*#batch c h w"],
    intrinsics: Float[Tensor, "*#batch 3 3"],
    shape: tuple[int, int],
    depths: Float[Tensor, "*#batch 1 h w"] | None = None,
) -> tuple[
    Float[Tensor, "*#batch c h_out w_out"],  # updated images
    Float[Tensor, "*#batch 3 3"],  # updated intrinsics
    Float[Tensor, "*#batch 1 h_out w_out"] | None,  # updated depths
]:
    *_, h_in, w_in = images.shape
    h_out, w_out = shape

    # Note that odd input dimensions induce half-pixel misalignments.
    row = (h_in - h_out) // 2
    col = (w_in - w_out) // 2

    # Center-crop the image.
    images = images[..., :, row : row + h_out, col : col + w_out]

    if depths is not None:
        depths = depths[..., row : row + h_out, col : col + w_out]

    # Adjust the intrinsics to account for the cropping.
    intrinsics = intrinsics.clone()
    intrinsics[..., 0, 0] *= w_in / w_out  # fx
    intrinsics[..., 1, 1] *= h_in / h_out  # fy

    
    if depths is not None:
        return images, intrinsics, depths
    else:
        return images, intrinsics


def rescale_and_crop(
    images: Float[Tensor, "*#batch c h w"],
    images_orig: Float[Tensor, "*#batch c h w"] | None,
    occlusion_images: Float[Tensor, "*#batch c h w"] | None,
    occlusion_masks: Float[Tensor, "*#batch c h w"] | None,
    intrinsics: Float[Tensor, "*#batch 3 3"],
    shape: tuple[int, int],
    intr_aug: bool = False,
    scale_range: tuple[float, float] = (0.77, 1.0),
    depths: Float[Tensor, "*#batch 1 h w"] | None = None,
) -> tuple[
    Float[Tensor, "*#batch c h_out w_out"],  # updated images
    Float[Tensor, "*#batch 3 3"],  # updated intrinsics
    Float[Tensor, "*#batch 1 h_out w_out"] | None,  # updated depths
]:
    if type(images) == list:
        images_new = []
        images_orig_new = []
        occlusion_images = []
        occlusion_masks = []
        intrinsics_new = []
        for i in range(len(images)):
            image = images[i]
            image_orig = images_orig[i] if images_orig is not None else None
            occlusion_image = occlusion_images[i] if occlusion_images is not None else None
            occlusion_mask = occlusion_masks[i] if occlusion_masks is not None else None
            intrinsic = intrinsics[i]
            
            *_, h_in, w_in = image.shape
            h_out, w_out = shape

            scale_factor = max(h_out / h_in, w_out / w_in)
            h_scaled = round(h_in * scale_factor)
            w_scaled = round(w_in * scale_factor)
            image = F.resize(image, (h_scaled, w_scaled))
            image = F.center_crop(image, (h_out, w_out))
            images_new.append(image)

            if image_orig is not None:
                image_orig = F.resize(image_orig, (h_scaled, w_scaled))
                image_orig = F.center_crop(image_orig, (h_out, w_out))
                images_orig_new.append(image_orig)
            else:
                images_orig_new.append(None)
            
            # if image_oth_fldr is not None:
            #     image_oth_fldr = F.resize(image_oth_fldr, (h_scaled, w_scaled))
            #     image_oth_fldr = F.center_crop(image_oth_fldr, (h_out, w_out))
            #     images_oth_fldr_new.append(image_oth_fldr)
            # else:
            #     images_oth_fldr_new.append(None)

            if occlusion_images is not None:
                occlusion_image = F.resize(occlusion_image, (h_scaled, w_scaled))
                occlusion_image = F.center_crop(occlusion_image, (h_out, w_out))
                occlusion_images.append(occlusion_image)
            else:
                occlusion_images.append(None)
            
            if occlusion_masks is not None:
                occlusion_mask = F.resize(occlusion_mask, (h_scaled, w_scaled))
                occlusion_mask = F.center_crop(occlusion_mask, (h_out, w_out))
                occlusion_masks.append(occlusion_mask)
            else:
                occlusion_masks.append(None)

            intrinsic_new = intrinsic.clone()
            intrinsic_new[..., 0, 0] *= w_scaled / w_in  # fx
            intrinsic_new[..., 1, 1] *= h_scaled / h_in  # fy
            intrinsics_new.append(intrinsic_new)
        
        if depths is not None:
            depths_new = []
            for i in range(len(depths)):
                depth = depths[i]
                depth = rescale_depth(depth, (h_out, w_out))
                depth = F.center_crop(depth, (h_out, w_out))
                depths_new.append(depth)
            return torch.stack(images_new), torch.stack(images_orig_new), torch.stack(occlusion_images), torch.stack(occlusion_masks), torch.stack(intrinsics_new), torch.stack(depths_new)
        else:
            return torch.stack(images_new), torch.stack(images_orig_new), torch.stack(occlusion_images), torch.stack(occlusion_masks), torch.stack(intrinsics_new)
    else:
        # we only support intr_aug for clean datasets
        *_, h_in, w_in = images.shape
        h_out, w_out = shape
        # assert h_out <= h_in and w_out <= w_in # to avoid the case that the image is too small, like co3d
        
        if intr_aug:
            scale = random.uniform(*scale_range)
            h_scale = round(h_out * scale)
            w_scale = round(w_out * scale)
        else:
            h_scale = h_out
            w_scale = w_out

        scale_factor = max(h_scale / h_in, w_scale / w_in)
        h_scaled = round(h_in * scale_factor)
        w_scaled = round(w_in * scale_factor)
        assert h_scaled == h_scale or w_scaled == w_scale

        # Reshape the images to the correct size. Assume we don't have to worry about
        # changing the intrinsics based on how the images are rounded.
        *batch, c, h, w = images.shape
        images = images.reshape(-1, c, h, w)
        images = torch.stack([rescale(image, (h_scaled, w_scaled)) for image in images])
        images = images.reshape(*batch, c, h_scaled, w_scaled)


        if images_orig is not None:
            image_orig = images_orig.reshape(-1, c, h, w)
            image_orig = torch.stack([rescale(image, (h_scaled, w_scaled)) for image in image_orig])
            images_orig = image_orig.reshape(*batch, c, h_scaled, w_scaled)
        else:
            images_orig = None

        # if images_oth_fldr is not None:
        #     image_oth_fldr = images_oth_fldr.reshape(-1, c, h, w)
        #     image_oth_fldr = torch.stack([rescale(image, (h_scaled, w_scaled)) for image in image_oth_fldr])
        #     images_oth_fldr = image_oth_fldr.reshape(*batch, c, h_scaled, w_scaled)
        # else:
        #     images_oth_fldr = None

        if occlusion_images is not None:
            occlusion_images = occlusion_images.reshape(-1, c, h, w)
            occlusion_images = torch.stack([rescale(image, (h_scaled, w_scaled)) for image in occlusion_images])
            occlusion_images = occlusion_images.reshape(*batch, c, h_scaled, w_scaled)
        else:
            occlusion_images = None

        if occlusion_masks is not None:
            occlusion_masks = occlusion_masks.reshape(-1, c, h, w)
            occlusion_masks = torch.stack([rescale(image, (h_scaled, w_scaled)) for image in occlusion_masks])
            occlusion_masks = occlusion_masks.reshape(*batch, c, h_scaled, w_scaled)
        else:
            occlusion_masks = None
        
        if depths is not None:
            if type(depths) == list:
                depths_new = []
                for i in range(len(depths)):
                    depth = depths[i]
                    depth = rescale_depth(depth, (h_scaled, w_scaled)) 
                    depths_new.append(depth)
                depths = torch.stack(depths_new)
            else:
                depths = depths.reshape(-1, h, w)
                depths = torch.stack([rescale_depth(depth, (h_scaled, w_scaled)) for depth in depths])
                depths = depths.reshape(*batch, h_scaled, w_scaled)
            
            images, intrinsics, depths = center_crop(images, intrinsics, (h_scale, w_scale), depths)
            images_orig, _, _ = center_crop(images_orig, intrinsics, (h_scale, w_scale), depths) if images_orig is not None else (None, None, None)
            # images_oth_fldr, _, _ = center_crop(images_oth_fldr, intrinsics, (h_scale, w_scale), depths) if images_oth_fldr is not None else (None, None, None)
            occlusion_images, _, _ = center_crop(occlusion_images, intrinsics, (h_scale, w_scale), depths) if occlusion_images is not None else (None, None, None)
            occlusion_masks, _, _ = center_crop(occlusion_masks, intrinsics, (h_scale, w_scale), depths) if occlusion_masks is not None else (None, None, None)

            if intr_aug:
                images = F.resize(images, size=(h_out, w_out), interpolation=F.InterpolationMode.BILINEAR)
                if images_orig is not None:
                    images_orig = F.resize(images_orig, size=(h_out, w_out), interpolation=F.InterpolationMode.BILINEAR)
                # if images_oth_fldr is not None:
                #     images_oth_fldr = F.resize(images_oth_fldr, size=(h_out, w_out), interpolation=F.InterpolationMode.BILINEAR)
                if occlusion_images is not None:
                    occlusion_images = F.resize(occlusion_images, size=(h_out, w_out), interpolation=F.InterpolationMode.BILINEAR)
                if occlusion_masks is not None:
                    occlusion_masks = F.resize(occlusion_masks, size=(h_out, w_out), interpolation=F.InterpolationMode.BILINEAR)
                depths = F.resize(depths, size=(h_out, w_out), interpolation=F.InterpolationMode.NEAREST)

            return images, images_orig, occlusion_images, occlusion_masks, intrinsics, depths
        else:
            images, intrinsics = center_crop(images, intrinsics, (h_scale, w_scale))
            images_orig, _ = center_crop(images_orig, intrinsics, (h_scale, w_scale))
            # images_oth_fldr, _ = center_crop(images_oth_fldr, intrinsics, (h_scale, w_scale))
            occlusion_images, _ = center_crop(occlusion_images, intrinsics, (h_scale, w_scale)) if occlusion_images is not None else (None, None)
            occlusion_masks, _ = center_crop(occlusion_masks, intrinsics, (h_scale, w_scale)) if occlusion_masks is not None else (None, None)

            if intr_aug:
                images = F.resize(images, size=(h_out, w_out))
                images_orig = F.resize(images_orig, size=(h_out, w_out))
                # images_oth_fldr = F.resize(images_oth_fldr, size=(h_out, w_out))
                if occlusion_images is not None:
                    occlusion_images = F.resize(occlusion_images, size=(h_out, w_out))
                if occlusion_masks is not None:
                    occlusion_masks = F.resize(occlusion_masks, size=(h_out, w_out))
            return images, images_orig, occlusion_images, occlusion_masks, intrinsics


def apply_crop_shim_to_views(views: AnyViews, shape: tuple[int, int], intr_aug: bool = False) -> AnyViews:
    if "depth" in views.keys():
        images, images_orig, occlusion_images, occlusion_masks, intrinsics, depths = rescale_and_crop(views["image"], views["image_orig"], views["occlusion_image"], views["occlusion_mask"], views["intrinsics"], shape, depths=views["depth"], intr_aug=intr_aug)
        return {
            **views,
            "image": images,
            "image_orig": images_orig,
            # "image_oth_fldr": images_oth_fldr,
            "occlusion_image": occlusion_images,
            "occlusion_mask": occlusion_masks,
            "intrinsics": intrinsics,
            "depth": depths,
        }
    else:
        images, images_orig, occlusion_images, occlusion_masks, intrinsics = rescale_and_crop(views["image"], views["image_orig"], views["intrinsics"], shape, intr_aug)

        return {
            **views,
            "image": images,
            "image_orig": images_orig,
            # "image_oth_fldr": images_oth_fldr,
            "occlusion_image": occlusion_images,
            "occlusion_mask": occlusion_masks,
            "intrinsics": intrinsics,
        }
        

def apply_crop_shim(example: AnyExample, shape: tuple[int, int], intr_aug: bool = False) -> AnyExample:
    """Crop images in the example."""
    return {
        **example,
        "context": apply_crop_shim_to_views(example["context"], shape, intr_aug),
        "target": apply_crop_shim_to_views(example["target"], shape, intr_aug),
    }
