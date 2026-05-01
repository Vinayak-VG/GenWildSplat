import copy

# VGGT parts
import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from tkinter import Image
from typing import List, Literal, Optional

import torch
import torch.nn.functional as F
import torchvision
from einops import rearrange
from huggingface_hub import PyTorchModelHubMixin
from jaxtyping import Float
from src.dataset.shims.bounds_shim import apply_bounds_shim
from src.dataset.shims.normalize_shim import apply_normalize_shim
from src.dataset.shims.patch_shim import apply_patch_shim
from src.dataset.types import BatchedExample, DataShim
from src.geometry.projection import sample_image_grid

from src.model.encoder.heads.vggt_dpt_gs_head import VGGT_DPT_GS_Head
from src.model.encoder.vggt.utils.geometry import (
    batchify_unproject_depth_map_to_point_map,
    unproject_depth_map_to_point_map,
)
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.utils.geometry import get_rel_pos  # used for model hub
from torch import nn, Tensor
from torch_scatter import scatter_add, scatter_max

from ..types import Gaussians
from .backbone import Backbone, BackboneCfg, get_backbone

from .backbone.croco.misc import transpose_to_landscape
from .common.gaussian_adapter import (
    GaussianAdapter,
    GaussianAdapterCfg,
    UnifiedGaussianAdapter,
)
from src.misc.image_io import prep_image
from .encoder import Encoder, EncoderOutput
from .heads import head_factory
from .visualization.encoder_visualizer_epipolar_cfg import EncoderVisualizerEpipolarCfg

root_path = os.path.abspath(".")
sys.path.append(root_path)

from src.model.encoder.heads.head_modules import TransformerBlockSelfAttn

from src.model.encoder.vggt.heads.dpt_head import DPTHead
from src.model.encoder.vggt.layers.mlp import Mlp
from src.model.encoder.vggt.models.vggt import VGGT

from src.model.encoder.segmentation_model import BinarySegmentationModel

inf = float("inf")

import matplotlib.pyplot as plt
import numpy as np

def plot_extrinsics_topdown(extr_da3, extr_vggt, save_path="extrinsics_topdown.png"):
    """
    Top-down (X-Z plane) plot of camera positions and viewing directions.
    extr_da3:  (B, V, 3, 4) tensor — w2c format
    extr_vggt: (B, V, 3, 4) tensor — w2c format
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, extr, title in zip(axes, [extr_da3, extr_vggt], ["DA3", "VGGT"]):
        # Take first batch element
        E = extr[0].detach().cpu().float()  # (V, 3, 4)
        R = E[:, :3, :3]  # (V, 3, 3)
        t = E[:, :3, 3]   # (V, 3)

        # Camera center in world coords: C = -R^T @ t
        cam_centers = -torch.bmm(R.transpose(1, 2), t.unsqueeze(-1)).squeeze(-1).numpy()  # (V, 3)

        # Viewing direction in world coords: z-axis of camera = R^T @ [0,0,1]
        z_axis = torch.tensor([0.0, 0.0, 1.0]).unsqueeze(0).expand(E.shape[0], -1)  # (V, 3)
        view_dirs = torch.bmm(R.transpose(1, 2), z_axis.unsqueeze(-1)).squeeze(-1).numpy()

        # Top-down: X-Z plane
        xs, zs = cam_centers[:, 0], cam_centers[:, 2]
        dx, dz = view_dirs[:, 0], view_dirs[:, 2]

        ax.scatter(xs, zs, c=np.arange(len(xs)), cmap="viridis", s=60, zorder=5, edgecolors="k", linewidths=0.5)
        arrow_scale = 0.15 * max(xs.ptp(), zs.ptp(), 1e-6)
        for i in range(len(xs)):
            ax.annotate("", xy=(xs[i] + dx[i] * arrow_scale, zs[i] + dz[i] * arrow_scale),
                         xytext=(xs[i], zs[i]),
                         arrowprops=dict(arrowstyle="->", color="red", lw=1.2))
            ax.text(xs[i], zs[i], f" {i}", fontsize=7, ha="left", va="bottom")

        ax.set_xlabel("X (world)")
        ax.set_ylabel("Z (world)")
        ax.set_title(f"{title} — Top-Down Camera Positions")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved extrinsics plot to {save_path}")


def plot_intrinsics(intr_da3, intr_vggt, save_path="intrinsics_comparison.png"):
    """
    Plot fx, fy, cx, cy vs view index for both methods.
    intr_da3:  (B, V, 3, 3) tensor
    intr_vggt: (B, V, 3, 3) tensor
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    K_da3 = intr_da3[0].detach().cpu().float().numpy()   # (V, 3, 3)
    K_vggt = intr_vggt[0].detach().cpu().float().numpy()

    V = K_da3.shape[0]
    views = np.arange(V)

    params = [
        ("fx", lambda K: K[:, 0, 0]),
        ("fy", lambda K: K[:, 1, 1]),
        ("cx", lambda K: K[:, 0, 2]),
        ("cy", lambda K: K[:, 1, 2]),
    ]

    for ax, (name, extract_fn) in zip(axes.flat, params):
        vals_da3 = extract_fn(K_da3)
        vals_vggt = extract_fn(K_vggt)

        ax.plot(views, vals_da3, "o-", label="DA3", markersize=4, linewidth=1.5)
        ax.plot(views, vals_vggt, "s--", label="VGGT", markersize=4, linewidth=1.5)
        ax.set_xlabel("View Index")
        ax.set_ylabel(name)
        ax.set_title(f"{name} vs View")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved intrinsics plot to {save_path}")


@dataclass
class OpacityMappingCfg:
    initial: float
    final: float
    warm_up: int


@dataclass
class GSHeadParams:
    dec_depth: int = 23
    patch_size: tuple[int, int] = (14, 14)
    enc_embed_dim: int = 2048
    dec_embed_dim: int = 2048
    feature_dim: int = 256
    depth_mode = ("exp", -inf, inf)
    conf_mode = True


@dataclass
class EncoderAnySplatCfg:
    name: Literal["anysplat"]
    anchor_feat_dim: int
    voxel_size: float
    n_offsets: int
    d_feature: int
    add_view: bool
    num_monocular_samples: int
    backbone: BackboneCfg
    visualizer: EncoderVisualizerEpipolarCfg
    gaussian_adapter: GaussianAdapterCfg
    apply_bounds_shim: bool
    opacity_mapping: OpacityMappingCfg
    gaussians_per_pixel: int
    num_surfaces: int
    gs_params_head_type: str
    input_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    input_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    pretrained_weights: str = ""
    pose_free: bool = True
    pred_pose: bool = True
    gt_pose_to_pts: bool = False
    gs_prune: bool = False
    opacity_threshold: float = 0.001
    gs_keep_ratio: float = 1.0
    pred_head_type: Literal["depth", "point"] = "point"
    freeze_backbone: bool = False
    freeze_module: Literal[
        "all",
        "global",
        "frame",
        "patch_embed",
        "patch_embed+frame",
        "patch_embed+global",
        "global+frame",
        "patch_embed+frame+global",
        "None",
    ] = "None"
    distill: bool = False
    render_conf: bool = False
    opacity_conf: bool = False
    conf_threshold: float = 0.1
    intermediate_layer_idx: Optional[List[int]] = None
    voxelize: bool = False
    use_extrinsics_injection: bool = False
    use_intrinsics_injection: bool = False
    use_intrinsics_fusion: bool = False
    use_intr_token_concat: bool = False
    use_ext_token_concat: bool = False
    use_1024_tgt_extrinsics_projection: bool = False
    predict_app_embeds: bool = False
    train_latent_model: bool = False
    data_appearance: bool = False
    use_occlusions_masks: bool = False
    sh_transform_arch: str = "mlp"
    pseudo_albedo_reg: bool = False
    use_depth_cam_from_distill: bool = False
    lumigauss_model: bool = False
    use_lumigauss_reg_loss: bool = False
    segmentation_mode: str = "None" # options: "none", "single", "multi"
    occlusion_start_step: int = 0
    
def rearrange_head(feat, patch_size, H, W):
    B = feat.shape[0]
    feat = feat.transpose(-1, -2).view(B, -1, H // patch_size, W // patch_size)
    feat = F.pixel_shuffle(feat, patch_size)  # B,D,H,W
    feat = rearrange(feat, "b d h w -> b (h w) d")
    return feat


class EncoderAnySplat(Encoder[EncoderAnySplatCfg]):
    backbone: nn.Module
    gaussian_adapter: GaussianAdapter

    def __init__(self, cfg: EncoderAnySplatCfg) -> None:
        super().__init__(cfg)
        print("✅ Using VGGT backbone")
        model_full = VGGT.from_pretrained("facebook/VGGT-1B")
        # VGGT is trained in bfloat16; keep the aggregator in that dtype to match the pretrained contract.
        self.aggregator = model_full.aggregator.to(torch.bfloat16)
        self.freeze_backbone = cfg.freeze_backbone
        self.distill = cfg.distill
        self.pred_pose = cfg.pred_pose
        self.sh_transform_arch = cfg.sh_transform_arch
        self.use_depth_cam_from_distill = cfg.use_depth_cam_from_distill
        self.lumigauss_model = cfg.lumigauss_model
        self.use_lumigauss_reg_loss = cfg.use_lumigauss_reg_loss
        self.use_occlusions_masks = cfg.use_occlusions_masks
        self.camera_head = model_full.camera_head
        self.segmentation_mode = cfg.segmentation_mode
        self.occlusion_start_step = cfg.occlusion_start_step
        if self.cfg.pred_head_type == "depth":
            self.depth_head = model_full.depth_head
        else:
            self.point_head = model_full.point_head

        if self.distill:
            self.distill_aggregator = copy.deepcopy(self.aggregator)
            self.distill_camera_head = copy.deepcopy(self.camera_head)
            self.distill_depth_head = copy.deepcopy(self.depth_head)
            for module in [
                self.distill_aggregator,
                self.distill_camera_head,
                self.distill_depth_head,
            ]:
                for param in module.parameters():
                    param.requires_grad = False

        if self.freeze_backbone:
            # Freeze backbone components
            if self.cfg.pred_head_type == "depth":
                for module in [self.aggregator, self.camera_head, self.depth_head]:
                    for name, param in module.named_parameters():
                        if "latent_model" in name:
                            param.requires_grad = True
                        else:
                            param.requires_grad = False
            else:
                for module in [self.aggregator, self.camera_head, self.point_head]:
                    for name, param in module.named_parameters():
                        param.requires_grad = False
        else:
            # aggregator freeze
            freeze_module = self.cfg.freeze_module
            if freeze_module == "None":
                pass

            elif freeze_module == "all":
                for param in self.aggregator.parameters():
                    param.requires_grad = False

            else:
                module_pairs = {
                    "patch_embed+frame": ["patch_embed", "frame"],
                    "patch_embed+global": ["patch_embed", "global"],
                    "global+frame": ["global", "frame"],
                }

                if freeze_module in module_pairs:
                    for name, param in self.aggregator.named_parameters():
                        if any(m in name for m in module_pairs[freeze_module]):
                            param.requires_grad = False
                else:
                    for name, param in self.named_parameters():
                        param.requires_grad = (
                            freeze_module not in name and "distill" not in name
                        )

        self.pose_free = cfg.pose_free
        if self.pose_free:
            self.gaussian_adapter = UnifiedGaussianAdapter(cfg.gaussian_adapter, cfg.use_1024_tgt_extrinsics_projection, cfg.predict_app_embeds, cfg.data_appearance, cfg.sh_transform_arch, cfg.lumigauss_model, cfg.use_lumigauss_reg_loss)
        else:
            self.gaussian_adapter = GaussianAdapter(cfg.gaussian_adapter)
        self.raw_gs_dim = 1 + self.gaussian_adapter.d_in  # 1 for opacity
        self.voxel_size = cfg.voxel_size
        self.gs_params_head_type = cfg.gs_params_head_type
        # fake backbone for head parameters
        head_params = GSHeadParams()
        self.gaussian_param_head = VGGT_DPT_GS_Head(
            dim_in=2048,
            patch_size=head_params.patch_size,
            output_dim=self.raw_gs_dim + 1,
            activation="norm_exp",
            conf_activation="expp1",
            features=head_params.feature_dim,
            lumigauss_model=self.lumigauss_model
        )

        if self.segmentation_mode == "single":
            self.segmentation_model = BinarySegmentationModel(method='single', patch_size=14, embed_dim=256, depth=4, num_heads=8, pos_init_hw=(14, 14))
        elif self.segmentation_mode == "multi":
            self.segmentation_model = BinarySegmentationModel(method='multiview', patch_size=14, embed_dim=256, depth=3, num_heads=8, pos_init_hw=(14, 14))

    def map_pdf_to_opacity(
        self,
        pdf: Float[Tensor, " *batch"],
        global_step: int,
    ) -> Float[Tensor, " *batch"]:
        # https://www.desmos.com/calculator/opvwti3ba9

        # Figure out the exponent.
        cfg = self.cfg.opacity_mapping
        x = cfg.initial + min(global_step / cfg.warm_up, 1) * (cfg.final - cfg.initial)
        exponent = 2**x

        # Map the probability density to an opacity.
        return 0.5 * (1 - (1 - pdf) ** exponent + pdf ** (1 / exponent))

    def normalize_pts3d(self, pts3ds, valid_masks, original_extrinsics=None):
        # normalize pts_all
        B = pts3ds.shape[0]
        pts3d_norms = []
        scale_factors = []
        for bs in range(B):
            pts3d, valid_mask = pts3ds[bs], valid_masks[bs]
            if original_extrinsics is not None:
                camera_c2w = original_extrinsics[bs]
                first_camera_w2c = (
                    camera_c2w[0].inverse().unsqueeze(0).repeat(pts3d.shape[0], 1, 1)
                )

                pts3d_homo = torch.cat(
                    [pts3d, torch.ones_like(pts3d[:, :, :, :1])], dim=-1
                )
                transformed_pts3d = torch.bmm(
                    first_camera_w2c, pts3d_homo.flatten(1, 2).transpose(1, 2)
                ).transpose(1, 2)[..., :3]
                scene_scale = torch.norm(
                    transformed_pts3d.flatten(0, 1)[valid_mask.flatten(0, 2).bool()],
                    dim=-1,
                ).mean()
            else:
                transformed_pts3d = pts3d[valid_mask]
                dis = transformed_pts3d.norm(dim=-1)
                scene_scale = dis.mean().clip(min=1e-8)
            # pts3d_norm[bs] = pts3d[bs] / scene_scale
            pts3d_norms.append(pts3d / scene_scale)
            scale_factors.append(scene_scale)
        return torch.stack(pts3d_norms, dim=0), torch.stack(scale_factors, dim=0)

    def align_pts_all_with_pts3d(
        self, pts_all, pts3d, valid_mask, original_extrinsics=None
    ):
        # align pts_all with pts3d
        B = pts_all.shape[0]

        # follow vggt's normalization implementation
        pts3d_norm, scale_factor = self.normalize_pts3d(
            pts3d, valid_mask, original_extrinsics
        )  # check if this is correct
        pts_all = pts_all * scale_factor.view(B, 1, 1, 1, 1)

        return pts_all

    def pad_tensor_list(self, tensor_list, pad_shape, value=0.0):
        padded = []
        for t in tensor_list:
            pad_len = pad_shape[0] - t.shape[0]
            if pad_len > 0:
                padding = torch.full(
                    (pad_len, *t.shape[1:]), value, device=t.device, dtype=t.dtype
                )
                t = torch.cat([t, padding], dim=0)
            padded.append(t)
        return torch.stack(padded)

    def voxelizaton_with_fusion(self, img_feat, pts3d, voxel_size, conf=None):
        # img_feat: B*V, C, H, W
        # pts3d: B*V, 3, H, W
        V, C, H, W = img_feat.shape
        pts3d_flatten = pts3d.permute(0, 2, 3, 1).flatten(0, 2)
        voxel_indices = (pts3d_flatten / voxel_size).round().int()  # [B*V*N, 3]
        unique_voxels, inverse_indices, counts = torch.unique(
            voxel_indices, dim=0, return_inverse=True, return_counts=True
        )

        # Flatten confidence scores and features
        conf_flat = conf.flatten()  # [B*V*N]
        anchor_feats_flat = img_feat.permute(0, 2, 3, 1).flatten(0, 2)  # [B*V*N, ...]

        # Compute softmax weights per voxel
        conf_voxel_max, _ = scatter_max(conf_flat, inverse_indices, dim=0)
        conf_exp = torch.exp(conf_flat - conf_voxel_max[inverse_indices])
        voxel_weights = scatter_add(
            conf_exp, inverse_indices, dim=0
        )  # [num_unique_voxels]
        weights = (conf_exp / (voxel_weights[inverse_indices] + 1e-6)).unsqueeze(
            -1
        )  # [B*V*N, 1]

        # Compute weighted average of positions and features
        weighted_pts = pts3d_flatten * weights
        weighted_feats = anchor_feats_flat.squeeze(1) * weights

        # Aggregate per voxel
        voxel_pts = scatter_add(
            weighted_pts, inverse_indices, dim=0
        )  # [num_unique_voxels, 3]
        voxel_feats = scatter_add(
            weighted_feats, inverse_indices, dim=0
        )  # [num_unique_voxels, feat_dim]

        return voxel_pts, voxel_feats

    def forward(
        self,
        image: torch.Tensor,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
        target_lgt_info: Optional[torch.Tensor] = None,
        context_images_orig: Optional[torch.Tensor] = None,
        interpolate_latent: bool = False,
        oth_fldr_image: Optional[torch.Tensor] = None,
    ) -> Gaussians:
        device = image.device
        b, v, _, h, w = image.shape
        distill_infos = {}
        if self.distill:
            distill_image = image.clone().detach()
            for module in [
                self.distill_aggregator,
                self.distill_camera_head,
                self.distill_depth_head,
            ]:
                for param in module.parameters():
                    param.data = param.data.to(device, non_blocking=True)

            with torch.no_grad():
                # Process with bfloat16 precision
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                    distill_aggregated_tokens_list, distill_patch_start_idx = (
                        self.distill_aggregator(
                            distill_image.to(torch.bfloat16),
                            intermediate_layer_idx=self.cfg.intermediate_layer_idx,
                            target_lgt_info=target_lgt_info.to(torch.bfloat16) if target_lgt_info is not None else None,
                            distill=True, occlusion_masks=context_images_orig,
                        )
                    )

                # Process with default precision
                with torch.amp.autocast("cuda", enabled=False):
                    # Get camera pose information
                    distill_pred_pose_enc_list = self.distill_camera_head(
                        distill_aggregated_tokens_list
                    )
                    last_distill_pred_pose_enc = distill_pred_pose_enc_list[-1]
                    distill_extrinsic, distill_intrinsic = pose_encoding_to_extri_intri(
                        last_distill_pred_pose_enc, image.shape[-2:]
                    )

                    # Get depth information
                    distill_depth_map, distill_depth_conf = self.distill_depth_head(
                        distill_aggregated_tokens_list,
                        images=distill_image,
                        patch_start_idx=distill_patch_start_idx,
                    )

                    # Convert depth to 3D points
                    distill_pts_all = batchify_unproject_depth_map_to_point_map(
                        distill_depth_map, distill_extrinsic, distill_intrinsic
                    )
                # Store results
                distill_infos["pred_pose_enc_list"] = distill_pred_pose_enc_list
                distill_infos["pts_all"] = distill_pts_all
                distill_infos["depth_map"] = distill_depth_map
                distill_infos["extrinsics"] = distill_extrinsic
                distill_infos["intrinsics"] = distill_intrinsic
                distill_infos["depth_conf"] = distill_depth_conf

                conf_threshold = torch.quantile(
                    distill_depth_conf.flatten(2, 3), 0.3, dim=-1, keepdim=True
                )  # Get threshold for each view
                conf_mask = distill_depth_conf > conf_threshold.unsqueeze(-1)
                distill_infos["conf_mask"] = conf_mask

                # Clean up to save memory
                del distill_aggregated_tokens_list, distill_patch_start_idx
                del distill_pred_pose_enc_list, last_distill_pred_pose_enc
                del distill_extrinsic, distill_intrinsic
                del distill_depth_map, distill_depth_conf, distill_image
                torch.cuda.empty_cache()

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            aggregated_tokens_list, patch_start_idx, context_gt_lgt_embeds, intr_extr_fused = self.aggregator(
                image.to(torch.bfloat16),
                intermediate_layer_idx=self.cfg.intermediate_layer_idx,
                target_lgt_info=target_lgt_info.to(torch.bfloat16) if target_lgt_info is not None else None,
                occlusion_masks=context_images_orig,
                interpolate_latent=interpolate_latent,
            )
            
        with torch.amp.autocast("cuda", enabled=False):
            if self.use_depth_cam_from_distill:
                pts_all = distill_infos["pts_all"]
                pred_pose_enc_list = distill_infos["pred_pose_enc_list"]
                extrinsic = distill_infos["extrinsics"]
                intrinsic = distill_infos["intrinsics"]
                depth_map = distill_infos["depth_map"]
                conf_valid_mask = torch.ones_like(distill_infos["depth_conf"], dtype=torch.bool)

            else:
                pred_pose_enc_list = self.camera_head(aggregated_tokens_list)
                last_pred_pose_enc = pred_pose_enc_list[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(
                    last_pred_pose_enc, image.shape[-2:]
                )  # only for debug

                if self.cfg.pred_head_type == "point":
                    pts_all, pts_conf = self.point_head(
                        aggregated_tokens_list,
                        images=image,
                        patch_start_idx=patch_start_idx,
                    )
                elif self.cfg.pred_head_type == "depth":
                    depth_map, depth_conf = self.depth_head(
                        aggregated_tokens_list,
                        images=image,
                        patch_start_idx=patch_start_idx,
                    )
                    pts_all = batchify_unproject_depth_map_to_point_map(
                        depth_map, extrinsic, intrinsic
                    )
                else:
                    raise ValueError(f"Invalid pred_head_type: {self.cfg.pred_head_type}")

                # render_conf/opacity_conf gate confidence-aware filtering; both are off in dl3dv but kept for other experiments.
                if self.cfg.render_conf:
                    conf_valid = torch.quantile(
                        depth_conf.flatten(0, 1), self.cfg.conf_threshold
                    )
                    conf_valid_mask = depth_conf > conf_valid
                else:
                    conf_valid_mask = torch.ones_like(depth_conf, dtype=torch.bool)

        if global_step > self.occlusion_start_step:
            if self.segmentation_mode in ["single", "multi"]:
                segmentation_map_logits = self.segmentation_model(image.permute(0, 1, 3, 4, 2))
                segmentation_map_logits = segmentation_map_logits.permute(0, 1, 4, 2, 3)  # B, V, 1, H, W
                # write code to visualise segmentation map here not in visualization dump
                segmentation_map = (segmentation_map_logits > 0.75).float() if segmentation_map_logits is not None else None
                segmentation_map = segmentation_map.repeat(1, 1, 3, 1, 1)  # B, V, 3, H, W
                segmentation_map_logits = segmentation_map_logits.repeat(1, 1, 3, 1, 1)  # B, V, 3, H, W
            else:
                segmentation_map_logits = None
                segmentation_map = None

            import random
            if interpolate_latent:
                superviser_mask = context_images_orig
                use_seg_map = False
            elif random.random() < 0.5 and global_step > self.occlusion_start_step + 200000000:
                superviser_mask = segmentation_map
                use_seg_map = True
            else:
                superviser_mask = context_images_orig
                use_seg_map = False

            if self.use_occlusions_masks:
                occlusion_masks = (superviser_mask - superviser_mask.min()) / (superviser_mask.max() - superviser_mask.min() + 1e-5)
                occlusion_masks = 1.0 - occlusion_masks  # invert mask: 1 for visible, 0 for occluded
                image = image * occlusion_masks
        else:
            segmentation_map = None
            use_seg_map = False
            segmentation_map_logits = None

        with torch.amp.autocast("cuda", enabled=False):
            if self.lumigauss_model:
                out = self.gaussian_param_head(
                    aggregated_tokens_list,
                    pts_all.permute(0, 1, 4, 2, 3),
                    image,
                    patch_start_idx=patch_start_idx,
                    image_size=(h, w),
                    intr_extr_fused=intr_extr_fused,
                )
            else:
                out = self.gaussian_param_head(
                    aggregated_tokens_list,
                    pts_all.permute(0, 1, 4, 2, 3),
                    image,
                    patch_start_idx=patch_start_idx,
                    image_size=(h, w),
                    intr_extr_fused=None,
                )

        del aggregated_tokens_list, patch_start_idx
        torch.cuda.empty_cache()

        pts_flat = pts_all.flatten(2, 3)
        scene_scale = pts_flat.norm(dim=-1).mean().clip(min=1e-8)

        anchor_feats, conf = out[:, :, : self.raw_gs_dim], out[:, :, self.raw_gs_dim]

        neural_feats_list, neural_pts_list = [], []
        if self.cfg.voxelize:
            for b_i in range(b):
                neural_pts, neural_feats = self.voxelizaton_with_fusion(
                    anchor_feats[b_i],
                    pts_all[b_i].permute(0, 3, 1, 2).contiguous(),
                    self.voxel_size,
                    conf=conf[b_i],
                )
                neural_feats_list.append(neural_feats)
                neural_pts_list.append(neural_pts)
        else:
            for b_i in range(b):
                neural_feats_list.append(
                    anchor_feats[b_i].permute(0, 2, 3, 1)[conf_valid_mask[b_i]]
                )
                neural_pts_list.append(pts_all[b_i][conf_valid_mask[b_i]])

        max_voxels = max(f.shape[0] for f in neural_feats_list)
        neural_feats = self.pad_tensor_list(
            neural_feats_list, (max_voxels,), value=-1e10
        )

        neural_pts = self.pad_tensor_list(
            neural_pts_list, (max_voxels,), -1e4
        )  # -1 == invalid voxel

        depths = neural_pts[..., -1].unsqueeze(-1)
        densities = neural_feats[..., 0].sigmoid()

        assert len(densities.shape) == 2, "the shape of densities should be (B, N)"
        assert neural_pts.shape[1] > 1, "the number of voxels should be greater than 1"

        opacity = self.map_pdf_to_opacity(densities, global_step).squeeze(-1)
        if self.cfg.opacity_conf:
            shift = torch.quantile(depth_conf, self.cfg.conf_threshold)
            opacity = opacity * torch.sigmoid(depth_conf - shift)[
                conf_valid_mask
            ].unsqueeze(
                0
            )  # little bit hacky

        # GS Prune, but only works when bs = 1
        # if want to support bs > 1, need to random prune gaussians based on the rank of opacity like LongLRM
        # Note: we not prune gaussians here, but we will try it in the future
        if self.cfg.gs_prune and b == 1:
            opacity_threshold = self.cfg.opacity_threshold
            gaussian_usage = opacity > opacity_threshold  # (B, N)

            print(
                f"based on opacity threshold {opacity_threshold}, pruned {gaussian_usage.shape[1] - neural_pts.shape[1]} gaussians out of {gaussian_usage.shape[1]}"
            )

            if (gaussian_usage.sum() / gaussian_usage.numel()) > self.cfg.gs_keep_ratio:
                # rank by opacity
                num_keep = int(gaussian_usage.shape[1] * self.cfg.gs_keep_ratio)
                idx_sort = opacity.argsort(dim=1, descending=True)
                keep_idx = idx_sort[:, :num_keep]
                gaussian_usage = torch.zeros_like(gaussian_usage, dtype=torch.bool)
                gaussian_usage.scatter_(1, keep_idx, True)

            neural_pts = neural_pts[gaussian_usage].view(b, -1, 3).contiguous()
            depths = depths[gaussian_usage].view(b, -1, 1).contiguous()
            neural_feats = (
                neural_feats[gaussian_usage].view(b, -1, self.raw_gs_dim).contiguous()
            )
            opacity = opacity[gaussian_usage].view(b, -1).contiguous()

            print(
                f"finally pruned {gaussian_usage.shape[1] - neural_pts.shape[1]} gaussians out of {gaussian_usage.shape[1]}"
            )

        with torch.amp.autocast("cuda", enabled=False):
            if self.lumigauss_model:
                gaussians, transfer_sh, environment_sh = self.gaussian_adapter.forward(
                    neural_pts,
                    depths,
                    opacity,
                    neural_feats[..., 1:].squeeze(2),
                    context_gt_lgt_embeds=context_gt_lgt_embeds,
                )
            else:
                gaussians = self.gaussian_adapter.forward(
                    neural_pts,
                    depths,
                    opacity,
                    neural_feats[..., 1:].squeeze(2),
                    context_gt_lgt_embeds=context_gt_lgt_embeds,
                )
        if visualization_dump is not None:
            visualization_dump["depth"] = rearrange(
                pts_all[..., -1].flatten(2, 3).unsqueeze(-1).unsqueeze(-1),
                "b v (h w) srf s -> b v h w srf s",
                h=h,
                w=w,
            )

        infos = {}
        infos["scene_scale"] = scene_scale
        infos["voxelize_ratio"] = densities.shape[1] / (h * w * v)
        infos["transfer_sh"] = transfer_sh if self.lumigauss_model else None
        infos["environment_sh"] = environment_sh if self.lumigauss_model else None
        infos["segmentation_map"] = segmentation_map if self.segmentation_mode == "single" or self.segmentation_mode == "multi" else None
        infos["use_seg_map"] = use_seg_map if self.segmentation_mode == "single" or self.segmentation_mode == "multi" else None
        infos["segmentation_map_logits"] = segmentation_map_logits if self.segmentation_mode == "single" or self.segmentation_mode == "multi" else None

        extrinsic_padding = (
            torch.tensor([0, 0, 0, 1], device=device, dtype=extrinsic.dtype)
            .view(1, 1, 1, 4)
            .repeat(b, v, 1, 1)
        )
        intrinsic = intrinsic.clone()  # Create a new tensor
        intrinsic = torch.stack(
            [intrinsic[:, :, 0] / w, intrinsic[:, :, 1] / h, intrinsic[:, :, 2]], dim=2
        )
    
        return EncoderOutput(
            gaussians=gaussians,
            pred_pose_enc_list=pred_pose_enc_list,
            pred_context_pose=dict(
                extrinsic=torch.cat([extrinsic, extrinsic_padding], dim=2).inverse(),
                intrinsic=intrinsic,
            ),
            depth_dict=dict(depth=depth_map, conf_valid_mask=conf_valid_mask, distill_depth=distill_infos["depth_map"] if self.distill else None),
            infos=infos,
            distill_infos=distill_infos,
        )

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_normalize_shim(
                batch,
                self.cfg.input_mean,
                self.cfg.input_std,
            )

            return batch

        return data_shim
