from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Literal
import os
import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
import torch.nn.functional as F

from ..geometry.projection import get_fov
from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler
from ..misc.cam_utils import camera_normalization
from .blend_image import blend_objects_single_image

@dataclass
class DatasetDl3dvCfg(DatasetCfgCommon):
    name: str
    roots: list[Path]
    baseline_min: float
    baseline_max: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    relative_pose: bool
    skip_bad_shape: bool
    avg_pose: bool
    rescale_to_1cube: bool
    intr_augment: bool
    normalize_by_pts3d: bool
    rescale_to_1cube: bool
    use_image_from_orig: bool
    use_occlusions_masks: bool
    use_sam_masks: bool
    pseudo_albedo_reg: bool
    use_final_model: bool

@dataclass
class DatasetDL3DVCfgWrapper:
    dl3dv: DatasetDl3dvCfg



class DatasetDL3DV(Dataset):
    cfg: DatasetDl3dvCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 100.0
    
    def __init__(
        self,
        cfg: DatasetDl3dvCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()
        
        # load data
        self.data_root = cfg.roots[0]
        self.data_list = []
        with open(f"{self.data_root}/{self.data_stage}/index.json", "r") as file:
            data_index = json.load(file)
        
        self.data_list = [
            os.path.join(self.data_root, item) for item in data_index
        ]  # train: 9900 test: 140
        if self.cfg.use_image_from_orig:
            self.orig_data_list = [
                os.path.join(self.data_root, item) for item in data_index
            ]  # train: 9900 test: 140
        self.scene_ids = {}
        self.scenes = {}
        self.scenes_orig = {}
        self.scene_ids_orig = {}
        index = 0
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(self.load_jsons, scene_path) for scene_path in sorted(self.data_list)]
            if self.cfg.use_image_from_orig:
                futures_orig = [executor.submit(self.load_jsons, scene_path) for scene_path in sorted(self.orig_data_list)]
                
                # Process futures in order to ensure matching scenes
                for i, (future, future_orig) in enumerate(zip(futures, futures_orig)):
                    scene_frames, scene_id = future.result()
                    self.scenes[scene_id] = scene_frames
                    self.scene_ids[index] = scene_id
                    
                    scene_frames_orig, scene_id_orig = future_orig.result()
                    self.scenes_orig[scene_id_orig] = scene_frames_orig
                    self.scene_ids_orig[index] = scene_id_orig
                    index += 1
                print(f"DL3DV: {self.stage}: loaded {len(self.scene_ids)} scenes")
            else:
                # Process only the main futures
                for future in as_completed(futures):
                    scene_frames, scene_id = future.result()
                    self.scenes[scene_id] = scene_frames
                    self.scene_ids[index] = scene_id
                    index += 1
                print(f"DL3DV: {self.stage}: loaded {len(self.scene_ids)} scenes")

    def convert_intrinsics(self, meta_data):
        store_h, store_w = meta_data["h"], meta_data["w"]
        fx, fy, cx, cy = (
            meta_data["fl_x"],
            meta_data["fl_y"],
            meta_data["cx"],
            meta_data["cy"],
        )
        intrinsics = np.eye(3, dtype=np.float32)
        intrinsics[0, 0] = float(fx) / float(store_w)
        intrinsics[1, 1] = float(fy) / float(store_h)
        intrinsics[0, 2] = float(cx) / float(store_w)
        intrinsics[1, 2] = float(cy) / float(store_h)
        return intrinsics
        
    def blender2opencv_c2w(self, pose):
        blender2opencv = np.array(
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
        )
        opencv_c2w = np.array(pose) @ blender2opencv
        return opencv_c2w.tolist()

    def load_jsons(self, scene_path):
        json_path = os.path.join(scene_path, "transforms.json")
        with open(json_path, "r") as f:
            data = json.load(f)
        
        scene_frames = []
        scene_id = scene_path.split("/")[-1].split(".")[0]
        for i, frame in enumerate(data["frames"]):
            frame_tmp = {}
            frame_tmp["file_path"] = os.path.join(scene_path, frame["file_path"])
            frame_tmp["intrinsics"] = self.convert_intrinsics(data).tolist()
            frame_tmp["extrinsics"] = self.blender2opencv_c2w(frame["transform_matrix"])
            scene_frames.append(frame_tmp)
        return scene_frames, scene_id

    def load_frames(self, frames, mask=False, oth_fldr=False, albedo=False, occlusion=False):
        with ThreadPoolExecutor(max_workers=32) as executor:
            # Create a list to store futures with their original indices
            futures_with_idx = []
            temp_files = []
            if occlusion:
                mask_with_idx = []

            for idx, file_path in enumerate(frames):
                # if self.cfg.use_sam_masks and mask:
                #     file_path = file_path["file_path"].replace("images", "yolo-masks")
                if self.cfg.pseudo_albedo_reg and mask:
                    # Use original clean image for pseudo albedo regularization
                    file_path = file_path["file_path"].replace("DL3DV-10K-Test", "DL3DV-10K").replace("DL3DV-10K-Test", "DL3DV-10K").replace("DL3DV-10K-DiffusionRenderer", "DL3DV-10K").replace("DL3DV-10K-DiffRendAll", "DL3DV-10K").replace("images", "images_8")
                elif mask:
                    file_path = file_path["file_path"].replace("images", "masks")
                elif oth_fldr:
                    file_path = file_path["file_path"].replace("DL3DV-10K-Occlusion", "DL3DV-10K").replace("DL3DV-10K-Subset-Occlusion", "DL3DV-10K").replace("images", "images_8")
                elif albedo:
                    file_path = file_path["file_path"].replace("images", "albedo")  #.replace("DL3DV-10K-Test", "DL3DV-10K").replace("DL3DV-10K-DiffusionRenderer", "DL3DV-10K").replace("DL3DV-10K-DiffRendAll", "DL3DV-10K").replace("images", "images_8")  # .replace("images", "albedo") # 
                elif occlusion:
                    # Override via GENWILDSPLAT_TEMP_DIR / GENWILDSPLAT_OCCLUSION_BANK env vars.
                    _temp_dir = os.environ.get("GENWILDSPLAT_TEMP_DIR", "/tmp/genwildsplat_blend")
                    _bank_dir = os.environ.get("GENWILDSPLAT_OCCLUSION_BANK", "data/occlusion_bank")
                    file_path, mask_path = blend_objects_single_image(file_path["file_path"].replace("images", "images_8"), _temp_dir, _bank_dir)
                    temp_files.extend([file_path, mask_path])
                else:
                    file_path = file_path["file_path"].replace("images", "images_8")

                futures_with_idx.append(
                    (
                        idx,
                        executor.submit(
                            lambda p: self.to_tensor(Image.open(p).convert("RGB")),
                            file_path,
                        ),
                    )
                )

                if occlusion:
                    mask_with_idx.append(
                        (
                            idx,
                            executor.submit(
                                lambda p: self.to_tensor(Image.open(p).convert("RGB")),
                                mask_path,
                            ),
                        )
                    )

                

            # Pre-allocate list with correct size to maintain order
            torch_images = [None] * len(frames)
            for idx, future in futures_with_idx:
                torch_images[idx] = future.result()
            # Check if all images have the same size
            sizes = set(img.shape for img in torch_images)
            if len(sizes) == 1:
                torch_images = torch.stack(torch_images)

            if occlusion:
                torch_mask = [None] * len(frames)
                for idx, future in mask_with_idx:
                    torch_mask[idx] = future.result()
                # Check if all masks have the same size
                sizes = set(mask.shape for mask in torch_mask)
                if len(sizes) == 1:
                    torch_mask = torch.stack(torch_mask)

                for tmp in temp_files:
                    if os.path.exists(tmp):
                        os.remove(tmp)

                return torch_images, torch_mask

        # Return as list if images have different sizes
        return torch_images

    def load_depth(self, frames):
        depth_list = []
        for frame_name in frames:
            depth_path = frame_name.replace("images", "depth").replace("jpg", "npy")
            depth = torch.from_numpy(np.load(depth_path))
            positive_depths = depth[depth > 0]
            if len(positive_depths) > 1000000:  # If more than 1M points, sample randomly
                indices = torch.randperm(len(positive_depths))[:1000000]
                positive_depths = positive_depths[indices]
            percentile_95 = torch.quantile(positive_depths, 0.95)
            # Set depth values greater than the 95th percentile to 0
            depth[depth > percentile_95] = 0
            depth_list.append(depth)

        return torch.stack(depth_list)
        
    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]
        
    def getitem(self, index: int, num_context_views: int, patchsize: tuple) -> dict:
        
        scene = self.scene_ids[index]
        example = self.scenes[scene]
        if self.cfg.use_image_from_orig:
            scene_orig = self.scene_ids_orig[index]
            example_orig = self.scenes_orig[scene_orig]
        # load poses
        extrinsics = []
        intrinsics = []
        for frame in example:
            extrinsic = frame["extrinsics"]
            intrinsic = frame["intrinsics"]
            extrinsics.append(extrinsic)
            intrinsics.append(intrinsic)
        
        extrinsics = np.array(extrinsics)
        intrinsics = np.array(intrinsics)
        extrinsics = torch.tensor(extrinsics, dtype=torch.float32)
        intrinsics = torch.tensor(intrinsics, dtype=torch.float32)
        
        try:
            context_indices, target_indices, overlap = self.view_sampler.sample(
                scene,
                num_context_views,
                extrinsics,
                intrinsics,
            )
        except ValueError:
            # Skip because the example doesn't have enough frames.
            raise Exception("Not enough frames")
        
        # Skip the example if the field of view is too wide.
        if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
            raise Exception("Field of view too wide")
        
        # Load the images.
        input_frames = [example[i] for i in context_indices]
        target_frame = [example[i] for i in target_indices]
        context_images = self.load_frames(input_frames)
        target_images = self.load_frames(target_frame)
        context_depth = torch.ones_like(context_images)[:, 0]
        target_depth = torch.ones_like(target_images)[:, 0]
        
        if self.cfg.use_image_from_orig:
            input_frames_orig = [example_orig[i] for i in context_indices]
            target_frame_orig = [example_orig[i] for i in target_indices]
            if (self.cfg.use_occlusions_masks or self.cfg.use_sam_masks or self.cfg.pseudo_albedo_reg) and not self.cfg.use_final_model:
                context_images_orig = self.load_frames(input_frames_orig, mask=True)
                target_images_orig = self.load_frames(target_frame_orig, mask=True)
            elif self.cfg.use_final_model:
                context_images_orig = self.load_frames(input_frames_orig, albedo=True)
                target_images_orig = self.load_frames(target_frame_orig, albedo=True)
            else:
                context_images_orig = self.load_frames(input_frames_orig, albedo=True)
                target_images_orig = self.load_frames(target_frame_orig, albedo=True)
            if self.cfg.use_occlusions_masks:
                context_images_oth_fldr = self.load_frames(input_frames_orig, oth_fldr=True)
                target_images_oth_fldr = self.load_frames(target_frame_orig, oth_fldr=True)
            else:
                context_images_oth_fldr = self.load_frames(input_frames_orig, albedo=True)
                target_images_oth_fldr = self.load_frames(target_frame_orig, albedo=True)
                # context_images_oth_fldr = None
                # target_images_oth_fldr = None
        else:
            context_images_orig = None
            target_images_orig = None
            context_images_oth_fldr = None
            target_images_oth_fldr = None
        
        if self.cfg.use_final_model:
            context_occlusion_images, context_occlusion_masks = self.load_frames(input_frames, occlusion=True)
            target_occlusion_images, target_occlusion_masks = self.load_frames(target_frame, occlusion=True)

        # Skip the example if the images don't have the right shape.
        context_image_invalid = context_images.shape[1:] != (3, *self.cfg.original_image_shape)
        target_image_invalid = target_images.shape[1:] != (3, *self.cfg.original_image_shape)
        if self.cfg.skip_bad_shape and (context_image_invalid or target_image_invalid):
            print(
                f"Skipped bad example. Context shape was "
                f"{context_images.shape} and target shape was "
                f"{target_images.shape}."
            )
            raise Exception("Bad example image shape")
        
        # Resize the world to make the baseline 1.
        context_extrinsics = extrinsics[context_indices]
        if self.cfg.make_baseline_1:
            a, b = context_extrinsics[0, :3, 3], context_extrinsics[-1, :3, 3]
            scale = (a - b).norm()
            if scale < self.cfg.baseline_min or scale > self.cfg.baseline_max:
                print(
                    f"Skipped {scene} because of baseline out of range: "
                    f"{scale:.6f}"
                )
                raise Exception("baseline out of range")
            extrinsics[:, :3, 3] /= scale
        else:
            scale = 1
        
        if self.cfg.relative_pose:
            extrinsics = camera_normalization(extrinsics[context_indices][0:1], extrinsics)

        if self.cfg.rescale_to_1cube:
            scene_scale = torch.max(torch.abs(extrinsics[context_indices][:, :3, 3])) # target pose is not included
            rescale_factor = 1 * scene_scale
            extrinsics[:, :3, 3] /= rescale_factor

        if torch.isnan(extrinsics).any() or torch.isinf(extrinsics).any():
            raise Exception("encounter nan or inf in input poses")

        if self.cfg.use_final_model:
            example = {
                "context": {
                    "extrinsics": extrinsics[context_indices],
                    "intrinsics": intrinsics[context_indices],
                    "image": context_images,
                    "image_orig": context_images_orig,
                    "image_oth_fldr": context_images_oth_fldr,
                    "occlusion_image": context_occlusion_images if self.cfg.use_final_model else None,
                    "occlusion_mask": context_occlusion_masks if self.cfg.use_final_model else None,
                    "depth": context_depth,
                    "near": self.get_bound("near", len(context_indices)) / scale,
                    "far": self.get_bound("far", len(context_indices)) / scale,
                    "index": context_indices,
                    # "overlap": overlap,
                },
                "target": {
                    "extrinsics": extrinsics[target_indices],
                    "intrinsics": intrinsics[target_indices],
                    "image": target_images,
                    "image_orig": target_images_orig,
                    "image_oth_fldr": target_images_oth_fldr,
                    "occlusion_image": target_occlusion_images if self.cfg.use_final_model else None,
                    "occlusion_mask": target_occlusion_masks if self.cfg.use_final_model else None,
                    "depth": target_depth,
                    "near": self.get_bound("near", len(target_indices)) / scale,
                    "far": self.get_bound("far", len(target_indices)) / scale,
                    "index": target_indices,
                },
                "scene": "dl3dv_"+scene,
            }
        else:
            example = {
                "context": {
                    "extrinsics": extrinsics[context_indices],
                    "intrinsics": intrinsics[context_indices],
                    "image": context_images,
                    "image_orig": context_images_orig,
                    "image_oth_fldr": context_images_oth_fldr,
                    "occlusion_image": context_images_orig,
                    "occlusion_mask": context_images_orig,
                    "depth": context_depth,
                    "near": self.get_bound("near", len(context_indices)) / scale,
                    "far": self.get_bound("far", len(context_indices)) / scale,
                    "index": context_indices,
                    # "overlap": overlap,
                },
                "target": {
                    "extrinsics": extrinsics[target_indices],
                    "intrinsics": intrinsics[target_indices],
                    "image": target_images,
                    "image_orig": target_images_orig,
                    "image_oth_fldr": target_images_oth_fldr,
                    "occlusion_image": target_images_orig,
                    "occlusion_mask": target_images_orig,
                    "depth": target_depth,
                    "near": self.get_bound("near", len(target_indices)) / scale,
                    "far": self.get_bound("far", len(target_indices)) / scale,
                    "index": target_indices,
                },
                "scene": "dl3dv_"+scene,
            }
        if self.stage == "train" and self.cfg.augment:
            example = apply_augmentation_shim(example)

        if self.stage == "train" and self.cfg.intr_augment:
            intr_aug = True
        else:
            intr_aug = False
        
        example = apply_crop_shim(example, (patchsize[0] * 14, patchsize[1] * 14), intr_aug=intr_aug)

        image_size = example["context"]["image"].shape[2:]
        context_intrinsics = example["context"]["intrinsics"].clone().detach().numpy()
        context_intrinsics[:, 0] = context_intrinsics[:, 0] * image_size[1]
        context_intrinsics[:, 1] = context_intrinsics[:, 1] * image_size[0]

        target_intrinsics = example["target"]["intrinsics"].clone().detach().numpy()
        target_intrinsics[:, 0] = target_intrinsics[:, 0] * image_size[1]
        target_intrinsics[:, 1] = target_intrinsics[:, 1] * image_size[0]

        context_pts3d_list, context_valid_mask_list = [], []
        target_pts3d_list, target_valid_mask_list = [], []

        context_pts3d = torch.ones_like(example["context"]["image"]).permute(0, 2, 3, 1) # [N, H, W, 3]
        context_valid_mask = torch.ones_like(example["context"]["image"])[:, 0].bool() # [N, H, W]

        target_pts3d = torch.ones_like(target_images).permute(0, 2, 3, 1) # [N, H, W, 3]
        target_valid_mask = torch.ones_like(target_images)[:, 0].bool() # [N, H, W]
        
        # normalize by context pts3d
        if self.cfg.normalize_by_pts3d:
            transformed_pts3d = context_pts3d[context_valid_mask]
            scene_factor = transformed_pts3d.norm(dim=-1).mean().clip(min=1e-8)

            context_pts3d /= scene_factor
            example["context"]["depth"] /= scene_factor
            example["context"]["extrinsics"][:, :3, 3] /= scene_factor

            target_pts3d /= scene_factor
            example["target"]["depth"] /= scene_factor
            example["target"]["extrinsics"][:, :3, 3] /= scene_factor
        
        example["context"]["pts3d"] = context_pts3d
        example["target"]["pts3d"] = target_pts3d
        example["context"]["valid_mask"] = context_valid_mask * -1
        example["target"]["valid_mask"] = target_valid_mask * -1

        return example

    def __getitem__(self, index_tuple: tuple) -> dict:
        index, num_context_views, patchsize_h = index_tuple
        patchsize_w = (self.cfg.input_image_shape[1] // 14)
        patchsize_h = (self.cfg.input_image_shape[0] // 14)
        try:
            return self.getitem(index, num_context_views, (patchsize_h, patchsize_w))
        except Exception as e:
            print(f"Error: {e}")
            index = np.random.randint(len(self))
            return self.__getitem__((index, num_context_views, patchsize_h))

    def convert_poses(
        self,
        poses,
    ):
        b, _ = poses.shape

        # Convert the intrinsics to a 3x3 normalized K matrix.
        intrinsics = torch.eye(3, dtype=torch.float32)
        intrinsics = repeat(intrinsics, "h w -> b h w", b=b).clone()
        fx, fy, cx, cy = poses[:, :4].T
        intrinsics[:, 0, 0] = fx
        intrinsics[:, 1, 1] = fy
        intrinsics[:, 0, 2] = cx
        intrinsics[:, 1, 2] = cy
        
        # Convert the extrinsics to a 4x4 OpenCV-style W2C matrix.
        w2c = repeat(torch.eye(4, dtype=torch.float32), "h w -> b h w", b=b).clone()
        w2c[:, :3] = rearrange(poses[:, 6:], "b (h w) -> b h w", h=3, w=4)
        return w2c.inverse(), intrinsics

    def convert_images(
        self,
        images: list[UInt8[Tensor, "..."]],
    ):
        torch_images = []
        for image in images:
            image = Image.open(BytesIO(image.numpy().tobytes()))
            torch_images.append(self.to_tensor(image))
        return torch.stack(torch_images)

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    @cached_property
    def index(self) -> dict[str, Path]:
        merged_index = {}
        data_stages = [self.data_stage]
        if self.cfg.overfit_to_scene is not None:
            data_stages = ("test", "train")
        for data_stage in data_stages:
            for root in self.cfg.roots:
                # Load the root's index.
                with (root / data_stage / "index.json").open("r") as f:
                    index = json.load(f)
                index = {k: Path(root / data_stage / v) for k, v in index.items()}

                # The constituent datasets should have unique keys.
                assert not (set(merged_index.keys()) & set(index.keys()))

                # Merge the root's index into the main index.
                merged_index = {**merged_index, **index}
        return merged_index

    def __len__(self) -> int:
        return len(self.scene_ids)