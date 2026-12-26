import torch
from jaxtyping import Float
from torch import Tensor

from ..types import AnyExample, AnyViews


def reflect_extrinsics(
    extrinsics: Float[Tensor, "*batch 4 4"],
) -> Float[Tensor, "*batch 4 4"]:
    reflect = torch.eye(4, dtype=torch.float32, device=extrinsics.device)
    reflect[0, 0] = -1
    return reflect @ extrinsics @ reflect


def reflect_views(views: AnyViews) -> AnyViews:
    if "depth" in views.keys():
        return {
            **views,
            "image": views["image"].flip(-1),
            "image_orig": views["image_orig"].flip(-1) if views["image_orig"] is not None else None,
            "occlusion_image": views["occlusion_image"].flip(-1) if views["occlusion_image"] is not None else None,
            "occlusion_mask": views["occlusion_mask"].flip(-1) if views["occlusion_mask"] is not None else None,
            "extrinsics": reflect_extrinsics(views["extrinsics"]),
            "depth": views["depth"].flip(-1),
        }
    else:
        return {
            **views,
            "image": views["image"].flip(-1),
            "image_orig": views["image_orig"].flip(-1) if views["image_orig"] is not None else None,
            "occlusion_image": views["occlusion_image"].flip(-1) if views["occlusion_image"] is not None else None,
            "occlusion_mask": views["occlusion_mask"].flip(-1) if views["occlusion_mask"] is not None else None,
            "extrinsics": reflect_extrinsics(views["extrinsics"]),
        }


def apply_augmentation_shim(
    example: AnyExample,
    generator: torch.Generator | None = None,
) -> AnyExample:
    """Randomly augment the training images."""
    # Do not augment with 50% chance.
    if torch.rand(tuple(), generator=generator) < 0.5:
        return example
    
    return {
        **example,
        "context": reflect_views(example["context"]),
        "target": reflect_views(example["target"]),
    }


