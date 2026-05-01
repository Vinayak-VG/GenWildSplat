from dataclasses import dataclass
from pathlib import Path
import gc
import random
from typing import Literal, Optional, Protocol, runtime_checkable, Any

import moviepy.editor as mpy
import torch
import torchvision
import wandb
from einops import pack, rearrange, repeat

from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from tabulate import tabulate
from torch import Tensor, nn, optim
import torch.nn.functional as F

from loss.loss_lpips import LossLpips
from loss.loss_mse import LossMse
from model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri

from ..loss.loss_distill import DistillLoss
from src.utils.render import generate_path
from src.utils.point import get_normal_map

from ..loss.loss_huber import HuberLoss, extri_intri_to_pose_encoding

from torchvision import transforms
from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim, abs_relative_difference, delta1_acc
from ..global_cfg import get_cfg
from ..loss import Loss
from ..loss.loss_point import Regr3D
from ..loss.loss_ssim import ssim
from ..misc.benchmarker import Benchmarker
from ..misc.cam_utils import update_pose, get_pnp_pose, rotation_6d_to_matrix
from ..misc.image_io import prep_image, save_image, save_video
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.nn_module_tools import convert_to_buffer
from ..misc.step_tracker import StepTracker
from ..misc.utils import inverse_normalize, vis_depth_map, confidence_map, get_overlap_tag
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from .decoder.decoder import Decoder, DepthRenderingMode
from .encoder import Encoder
from .encoder.visualization.encoder_visualizer import EncoderVisualizer
from .ply_export import export_ply
import psutil, os, torch, time
import math
import torch
import torchvision.transforms as T
from PIL import Image
import os
import sys
from contextlib import contextmanager
from lpips import LPIPS
from src.misc.nn_module_tools import convert_to_buffer

@contextmanager
def suppress_stdout_stderr():
    """Suppress stdout and stderr (for progress bars that write directly)."""
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

def penalize_outside_range(tensor, lower_bound=0.0, upper_bound=1.0):
    error = 0
    below_lower_bound = tensor[tensor < lower_bound]
    above_upper_bound = tensor[tensor > upper_bound]
    if below_lower_bound.numel():
        error += torch.mean((below_lower_bound - lower_bound) ** 2)
    if above_upper_bound.numel():
        error += torch.mean((above_upper_bound - upper_bound) ** 2)
    return error

def eval_sh_point(n, env):
    '''
    Computes lighting from eq.(3) in:
    An Efficient Representation for Irradiance Environment Maps by Ravi Ramamoorthi
    https://cseweb.ucsd.edu/~ravir/papers/envmap/envmap.pdf.

    This function evaluates the SH value for a point, used to lit an object with a single point from the environment map.

    Args: (N_samples, N, 3, 9)
       n - Normal vector, [B, 3] or [W, H, 3]
       env - Vector with SH coefficients, [3x9] or [B, 3, 9]

    Outputs:
       Evaluated SH value for the given normal vector, [B, 3] or [W, H, 3]
    '''
    
    c1 = 0.282095
    c2 = 0.488603
    c3 = 1.092548
    c4 = 0.315392
    c5 = 0.546274
    
    c = env
    if len(c.shape)==1:
        c=c.unsqueeze(0) #expand for batch
    if c.shape[1]!=9: # by default we need transpose, but just a check
        c=torch.transpose(c, -1, -2)

    x, y, z = n[:, :, 0, None], n[:, :, 1, None], n[:, :, 2, None]

    irradiance = (
        c[:, :, 0] * c1 +
        c[:, :, 1] * c2*y +
        c[:, :, 2] * c2*z +
        c[:, :, 3] * c2*x +
        c[:, :, 4] * c3*x*y +
        c[:, :, 5] * c3*y*z +
        c[:, :, 6] * c4*(3*z*z-1) +
        c[:, :, 7] * c3*x*z +
        c[:, :, 8] * c5*(x*x-y*y)
    )

    return irradiance

def compute_sh_gauss_losses(transfer_sh, environment_sh):
    pass

import torch
import torch.nn as nn
import torch.nn.functional as F

class BCEDiceLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6, pos_weight=None):
        """
        alpha: weight for BCEWithLogitsLoss
        beta:  weight for Dice loss
        smooth: numerical stability for Dice
        pos_weight: optional class balancing for BCE (torch.Tensor or float)
        """
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.smooth = float(smooth)
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # binary case

    @staticmethod
    def _ensure_shape(logits, targets):
        """
        Normalize inputs to shapes:
        - logits: (B, 1, V, H, W) or (B, 1, H, W)
        - targets: (B, 1, V, H, W) or (B, 1, H, W)
        Accepts the following input shapes and converts accordingly:
        - (B, V, H, W) or (B, V, H, W, 1)
        - (B, H, W) or (B, H, W, 1)
        - (B, 1, H, W)
        - (B, 1, V, H, W)
        """
        # If targets are int/long, cast to float
        if targets.dtype != torch.float32 and targets.dtype != torch.float64 and targets.dtype != torch.float16:
            targets = targets.float()

        # Squeeze last dim if it's a singleton channel at the end
        if logits.dim() == 5 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)  # (B, V, H, W)
        if targets.dim() == 5 and targets.shape[-1] == 1:
            targets = targets.squeeze(-1)  # (B, V, H, W)

        # Handle (B, H, W)
        if logits.dim() == 3:
            logits = logits.unsqueeze(1)  # (B, 1, H, W)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)  # (B, 1, H, W)

        # Handle (B, V, H, W) -> put channel at dim=1
        if logits.dim() == 4 and logits.shape[1] != 1:
            # Assume (B, V, H, W)
            logits = logits.unsqueeze(1)  # (B, 1, V, H, W)
        if targets.dim() == 4 and targets.shape[1] != 1:
            targets = targets.unsqueeze(1)  # (B, 1, V, H, W)

        # Now logits/targets are either (B, 1, H, W) or (B, 1, V, H, W)
        return logits, targets

    def dice_loss(self, logits, targets):
        """
        Computes soft Dice on the same normalized shapes.
        Reductions:
          - if shape is (B, 1, H, W): sum over H,W
          - if shape is (B, 1, V, H, W): sum over V,H,W
        """
        logits, targets = self._ensure_shape(logits, targets)
        probs = torch.sigmoid(logits)

        if probs.dim() == 4:
            # (B, 1, H, W)
            dims = (1, 2, 3)
        elif probs.dim() == 5:
            # (B, 1, V, H, W)
            dims = (1, 2, 3, 4)
        else:
            raise ValueError(f"Unexpected tensor dim for dice: {probs.shape}")

        intersection = (probs * targets).sum(dim=dims)
        union = probs.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()

    def forward(self, logits, targets):
        """
        logits: raw logits shaped (B,V,H,W), (B,V,H,W,1), (B,1,H,W), (B,1,V,H,W), or (B,H,W)
        targets: same shape semantics as logits, binary {0,1}
        Returns: alpha * BCEWithLogits + beta * Dice
        """
        logits, targets = self._ensure_shape(logits, targets)

        # BCEWithLogitsLoss expects (N, C, ...) and targets same shape
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice_loss(logits, targets)
        return self.alpha * bce_loss + self.beta * dice_loss

class BCETverskyLoss(nn.Module):
    """
    Combined loss: weighted BCE + (Focal) Tversky loss.
    - alpha_bce, beta_tv: combination weights for BCE vs Tversky
    - tv_alpha (α) penalizes false positives, tv_beta (β) penalizes false negatives
    - gamma: Focal exponent (gamma=1 gives standard Tversky)
    - pos_weight: weight for the positive class in BCEWithLogitsLoss
    """
    def __init__(self, alpha_bce=0.7, beta_tv=0.3, 
                 tv_alpha=0.3, tv_beta=0.7, gamma=1.0, 
                 smooth=1e-6, pos_weight=None):
        super().__init__()
        self.alpha_bce = alpha_bce
        self.beta_tv = beta_tv
        self.tv_alpha = tv_alpha
        self.tv_beta = tv_beta
        self.gamma = gamma
        self.smooth = smooth
        # Weighted BCE (pos_weight emphasizes positive class)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        # Ensure logits/targets shape: (N,1,H,W) or (N,1,D,H,W)
        if targets.dim() == logits.dim()-1:
            targets = targets.unsqueeze(1)
        bce_loss = self.bce(logits, targets)

        # Compute Tversky
        probs = torch.sigmoid(logits)
        # Flatten spatial dimensions
        dims = (1,2,3) if probs.dim()==4 else (1,2,3,4)
        TP = (probs * targets).sum(dim=dims)
        FP = ((1 - targets) * probs).sum(dim=dims)
        FN = (targets * (1 - probs)).sum(dim=dims)
        tversky = (TP + self.smooth) / (TP + self.tv_alpha * FP + self.tv_beta * FN + self.smooth)
        # Focal Tversky (if gamma>1)
        tv_loss = torch.pow((1 - tversky), self.gamma).mean()

        # Combine BCE and Tversky losses
        return self.alpha_bce * bce_loss + self.beta_tv * tv_loss

@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    backbone_lr_multiplier: float


@dataclass
class TestCfg:
    output_path: Path
    align_pose: bool
    pose_align_steps: int
    rot_opt_lr: float
    trans_opt_lr: float
    compute_scores: bool
    save_image: bool
    save_video: bool
    save_compare: bool
    generate_video: bool
    mode: Literal["inference", "evaluation"]
    image_folder: str


@dataclass
class TrainCfg:
    output_path: Path
    depth_mode: DepthRenderingMode | None
    print_log_every_n_steps: int
    pose_loss_alpha: float = 1.0
    pose_loss_delta: float = 1.0
    cxt_depth_weight: float = 0.01
    weight_pose: float = 1.0
    weight_depth: float = 1.0
    weight_normal: float = 1.0
    render_ba: bool = False
    render_ba_after_step: int = 0
    use_occlusions_masks: bool = False
    use_difix3d: bool = False
    difix3d_weight_mse: float = 0.0
    difix3d_weight_lpips: float = 0.0
    temp_save_path: str = ""
    use_final_model: bool = False
    occlusion_start_step: int = 0


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    model: nn.Module
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        model: nn.Module,
        losses: list[Loss],
        step_tracker: StepTracker | None
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker
        
        # Set up the model.
        self.encoder_visualizer = None
        self.model = model
        self.data_shim = get_data_shim(self.model.encoder)
        self.losses = nn.ModuleList(losses)
        
        if self.model.encoder.pred_pose:
            self.loss_pose = HuberLoss(alpha=self.train_cfg.pose_loss_alpha, delta=self.train_cfg.pose_loss_delta)
        
        if self.model.encoder.distill:
            self.loss_distill = DistillLoss(
                delta=self.train_cfg.pose_loss_delta,
                weight_pose=self.train_cfg.weight_pose,
                weight_depth=self.train_cfg.weight_depth,
                weight_normal=self.train_cfg.weight_normal
            )

        # This is used for testing.
        self.benchmarker = Benchmarker()

        self.lpips_difix3d = LPIPS(net="vgg")
        for p in self.lpips_difix3d.parameters():
            p.requires_grad = False
        self.lpips_difix3d.eval()
        convert_to_buffer(self.lpips_difix3d, persistent=False)
        self.segmentation_criterion = BCETverskyLoss()

    def on_train_epoch_start(self) -> None:
        # our custom dataset and sampler has to have epoch set by calling set_epoch
        if hasattr(self.trainer.datamodule.train_loader.dataset, "set_epoch"):
            self.trainer.datamodule.train_loader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.datamodule.train_loader.sampler, "set_epoch"):
            self.trainer.datamodule.train_loader.sampler.set_epoch(self.current_epoch)

    def on_validation_epoch_start(self) -> None:
        print(f"Validation epoch start on rank {self.trainer.global_rank}")
        # our custom dataset and sampler has to have epoch set by calling set_epoch
        if hasattr(self.trainer.datamodule.val_loader.dataset, "set_epoch"):
            self.trainer.datamodule.val_loader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.datamodule.val_loader.sampler, "set_epoch"):
            self.trainer.datamodule.val_loader.sampler.set_epoch(self.current_epoch)
        
    def training_step(self, batch, batch_idx):
        # combine batch from different dataloaders
        # torch.cuda.empty_cache()
        if isinstance(batch, list):
            batch_combined = None
            for batch_per_dl in batch:
                if batch_combined is None:
                    batch_combined = batch_per_dl
                else:
                    for k in batch_combined.keys():
                        if isinstance(batch_combined[k], list):
                            batch_combined[k] += batch_per_dl[k]
                        elif isinstance(batch_combined[k], dict):
                            for kk in batch_combined[k].keys():
                                batch_combined[k][kk] = torch.cat([batch_combined[k][kk], batch_per_dl[k][kk]], dim=0)
                        else:
                            raise NotImplementedError
            batch = batch_combined

        batch: BatchedExample = self.data_shim(batch)

        b, v, c, h, w = batch["context"]["image"].shape
        context_image = (batch["context"]["image"] + 1) / 2
        context_images_orig = (batch["context"]["image_orig"] + 1) / 2 if batch["context"]["image_orig"] is not None else None
        occlusion_image = (batch["context"]["occlusion_image"] + 1) / 2 if batch["context"]["occlusion_image"] is not None else None
        occlusion_mask = (batch["context"]["occlusion_mask"] + 1) / 2 if batch["context"]["occlusion_mask"] is not None else None
        
        # Run the model.
        visualization_dump = None
        if self.train_cfg.occlusion_start_step < self.global_step:
            encoder_output, output = self.model(occlusion_image, self.global_step, visualization_dump=visualization_dump, target_lgt_info=occlusion_image, context_images_orig=occlusion_mask, oth_fldr_image=context_image)
        else:
            encoder_output, output = self.model(context_image, self.global_step, visualization_dump=visualization_dump, target_lgt_info=context_image, context_images_orig=None, oth_fldr_image=context_image)
        gaussians, pred_pose_enc_list, depth_dict = encoder_output.gaussians, encoder_output.pred_pose_enc_list, encoder_output.depth_dict
        pred_context_pose = encoder_output.pred_context_pose
        infos = encoder_output.infos
        distill_infos = encoder_output.distill_infos

        num_context_views = pred_context_pose['extrinsic'].shape[1]

        using_index = torch.arange(num_context_views, device=gaussians.means.device)
        batch["using_index"] = using_index
        
        target_gt = (batch["context"]["image"] + 1) / 2

        if self.train_cfg.use_occlusions_masks and self.train_cfg.occlusion_start_step < self.global_step:
            if infos["use_seg_map"]:
                superviser_mask = infos["segmentation_map"]
            else:
                superviser_mask = occlusion_mask

            superviser_mask = (superviser_mask - torch.min(superviser_mask)) / (torch.max(superviser_mask) - torch.min(superviser_mask) + 1e-8)
            superviser_mask = torch.clamp(superviser_mask, 0, 1)
            superviser_mask = 1 - superviser_mask
            unmasked_target_gt = target_gt
            target_gt = target_gt * superviser_mask
            unmasked_output_color = output.color
            output.color = output.color * superviser_mask
            batch["context"]["image"] = batch["context"]["image"] * superviser_mask
            output.depth = output.depth * superviser_mask[:, :, 0]
            depth_dict['depth'] = depth_dict['depth'] * superviser_mask[:, :, 0:1].permute(0, 1, 3, 4, 2)
            distill_infos['depth_map'] = distill_infos['depth_map'] * superviser_mask[:, :, 0:1].permute(0, 1, 3, 4, 2)

        scene_scale = infos["scene_scale"]
        self.log("train/scene_scale", infos["scene_scale"])
        self.log("train/voxelize_ratio", infos["voxelize_ratio"])

        # Compute metrics.
        psnr_probabilistic = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
        )
        self.log("train/psnr_probabilistic", psnr_probabilistic.mean())

        consis_absrel = abs_relative_difference(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
            rearrange(distill_infos['conf_mask'], "b v h w -> (b v) h w"),
        )
        self.log("train/consis_absrel", consis_absrel.mean())

        consis_delta1 = delta1_acc(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
            rearrange(distill_infos['conf_mask'], "b v h w -> (b v) h w"),
        )
        self.log("train/consis_delta1", consis_delta1.mean())
        
        # Compute and log loss.
        total_loss = 0

        depth_dict['distill_infos'] = distill_infos
        with torch.amp.autocast('cuda', enabled=False):
            for loss_fn in self.losses:
                loss = loss_fn.forward(output, batch, gaussians, depth_dict, self.global_step)
                self.log(f"loss/{loss_fn.name}", loss)
                total_loss = total_loss + loss

            if depth_dict is not None and "depth" in get_cfg()["loss"].keys() and self.train_cfg.cxt_depth_weight > 0:
                depth_loss_idx = list(get_cfg()["loss"].keys()).index("depth")
                depth_loss_fn = self.losses[depth_loss_idx].ctx_depth_loss
                loss_depth = depth_loss_fn(depth_dict["depth_map"], depth_dict["depth_conf"], batch, cxt_depth_weight=self.train_cfg.cxt_depth_weight)
                self.log("loss/ctx_depth", loss_depth)
                total_loss = total_loss + loss_depth

            if distill_infos is not None:
                # distill ctx pred_pose & depth & normal
                loss_distill_list = self.loss_distill(distill_infos, pred_pose_enc_list, output, batch)
                self.log("loss/distill", loss_distill_list['loss_distill'])
                self.log("loss/distill_pose", loss_distill_list['loss_pose'])
                self.log("loss/distill_depth", loss_distill_list['loss_depth'])
                self.log("loss/distill_normal", loss_distill_list['loss_normal'])
                total_loss = total_loss + loss_distill_list['loss_distill']

            if self.train_cfg.use_difix3d and self.train_cfg.occlusion_start_step < self.global_step:
                # difix3d loss between output.color and target_gt
                delta = unmasked_output_color - context_image
                difix3d_loss_mse = torch.nan_to_num((delta**2).mean(), nan=0.0, posinf=0.0, neginf=0.0)
                difix3d_loss_mse = difix3d_loss_mse * self.train_cfg.difix3d_weight_mse
                difix3d_loss_lpips = self.lpips_difix3d.forward(
                    rearrange(unmasked_output_color, "b v c h w -> (b v) c h w"),
                    rearrange(context_image, "b v c h w -> (b v) c h w"),
                    normalize=True,
                )
                difix3d_loss_lpips = self.train_cfg.difix3d_weight_lpips * torch.nan_to_num(difix3d_loss_lpips.mean(), nan=0.0, posinf=0.0, neginf=0.0)
                self.log("loss/difix3d_mse", difix3d_loss_mse)
                self.log("loss/difix3d_lpips", difix3d_loss_lpips)
                total_loss = total_loss + difix3d_loss_mse + difix3d_loss_lpips

            if output.albedo is not None:
                if self.global_step % 100 == 0:
                    albedo_PIL = prep_image(output.albedo[0,0])
                    context_images_orig_PIL = prep_image(context_images_orig[0,0])
                    images_vis = [wandb.Image(albedo_PIL, caption="Predicted Image"),
                            wandb.Image(context_images_orig_PIL, caption="Restored Image")]
                    self.logger.experiment.log({"Albedo": images_vis})
                loss_mse_albedo = F.mse_loss(output.albedo, context_images_orig)
                self.log("loss/mse_albedo", loss_mse_albedo)
                loss_lpips_albedo = self.lpips_difix3d.forward(
                    rearrange(output.albedo, "b v c h w -> (b v) c h w"),
                    rearrange(context_images_orig, "b v c h w -> (b v) c h w"),
                    normalize=True,
                )
                loss_lpips_albedo = torch.nan_to_num(loss_lpips_albedo.mean(), nan=0.0, posinf=0.0, neginf=0.0)
                self.log("loss/lpips_albedo", loss_lpips_albedo)
                total_loss = total_loss + 0 * loss_mse_albedo + 0 * 0.05 * loss_lpips_albedo


            if infos["segmentation_map"] is not None and self.train_cfg.occlusion_start_step < self.global_step:
                # Need to consider for Batch size > 1
                segmentation_map = infos["segmentation_map_logits"]
                if self.global_step % 100 == 0:
                    segmentation_map_PIL = prep_image(segmentation_map[0, 0, 0])
                    occlusion_mask_PIL = prep_image(1 - occlusion_mask[0, 0, 0])
                    images_vis = [wandb.Image(segmentation_map_PIL, caption="Predicted Segmentation"),
                            wandb.Image(occlusion_mask_PIL, caption="Ground Truth Segmentation")]
                    self.logger.experiment.log({"Segmentation": images_vis})

                segmentation_loss = self.segmentation_criterion(segmentation_map.permute(0, 1, 3, 4, 2)[:, :, :, :, 0:1], 1 - occlusion_mask.permute(0, 1, 3, 4, 2)[:, :, :, :, 0:1])
                self.log("loss/segmentation", segmentation_loss)
                total_loss = total_loss + 0.1 * segmentation_loss

        self.log("loss/total", total_loss)

        # Skip batch if loss is too high after certain step
        SKIP_AFTER_STEP = 20000  
        LOSS_THRESHOLD = 0.3
        if self.global_step > SKIP_AFTER_STEP and total_loss > LOSS_THRESHOLD:
            print(f"Skipping batch with high loss ({total_loss:.6f}) at step {self.global_step} on Rank {self.global_rank}")
            # set to a really small number
            return total_loss * 1e-10

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            print(
                f"train step {self.global_step}; "
                f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"loss = {total_loss:.6f}; "
            )
            
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor
        
        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)
        
        del batch, encoder_output, output, gaussians, pred_pose_enc_list, depth_dict, distill_infos
        gc.collect()
        torch.cuda.empty_cache()

        return total_loss
    
    def on_after_backward(self):
        total_norm = 0.0
        counter = 0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
                counter += 1
        total_norm = (total_norm / counter) ** 0.5
        self.log("loss/grad_norm", total_norm)
        
    def test_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1
        if batch_idx % 100 == 0:
            print(f"Test step {batch_idx:0>6}.")
        
        # Render Gaussians.
        with self.benchmarker.time("encoder"):
            gaussians = self.model.encoder(
                (batch["context"]["image"]+1)/2,
                self.global_step,
                target_lgt_info=(batch["target"]["image"]+1)/2
            )[0]
        # export_ply(gaussians.means[0], gaussians.scales[0], gaussians.rotations[0], gaussians.harmonics[0], gaussians.opacities[0], Path("gaussians.ply"))
        # align the target pose
        if self.test_cfg.align_pose:
            output = self.test_step_align(batch, gaussians)
        else:
            with self.benchmarker.time("decoder", num_calls=v):
                output = self.model.decoder.forward(
                    gaussians,
                    batch["target"]["extrinsics"],
                    batch["target"]["intrinsics"],
                    batch["target"]["near"],
                    batch["target"]["far"],
                    (h, w),
                )
        
        # compute scores
        if self.test_cfg.compute_scores:
            overlap = batch["context"]["overlap"][0]
            overlap_tag = get_overlap_tag(overlap)

            rgb_pred = output.color[0]
            rgb_gt = batch["target"]["image"][0]
            all_metrics = {
                f"lpips_ours": compute_lpips(rgb_gt, rgb_pred).mean(),
                f"ssim_ours": compute_ssim(rgb_gt, rgb_pred).mean(),
                f"psnr_ours": compute_psnr(rgb_gt, rgb_pred).mean(),
            }
            methods = ['ours']

            self.log_dict(all_metrics)
            self.print_preview_metrics(all_metrics, methods, overlap_tag=overlap_tag)
        
        # Save images.
        (scene,) = batch["scene"]
        name = get_cfg()["wandb"]["name"]
        path = self.test_cfg.output_path / name
        if self.test_cfg.save_image:
            for index, color in zip(batch["target"]["index"][0], output.color[0]):
                save_image(color, path / scene / f"color/{index:0>6}.png")

        if self.test_cfg.save_video:
            frame_str = "_".join([str(x.item()) for x in batch["context"]["index"][0]])
            save_video(
                [a for a in output.color[0]],
                path / "video" / f"{scene}_frame_{frame_str}.mp4",
            )

        if self.test_cfg.save_compare:
            # Construct comparison image.
            context_img = inverse_normalize(batch["context"]["image"][0])
            comparison = hcat(
                add_label(vcat(*context_img), "Context"),
                add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
                add_label(vcat(*rgb_pred), "Target (Prediction)"),
            )
            save_image(comparison, path / f"{scene}.png")
                
    def test_step_align(self, batch, gaussians):
        self.model.encoder.eval()
        # freeze all parameters
        for param in self.model.encoder.parameters():
            param.requires_grad = False

        b, v, _, h, w = batch["target"]["image"].shape
        output_c2ws = batch["target"]["extrinsics"]
        with torch.set_grad_enabled(True):
            cam_rot_delta = nn.Parameter(torch.zeros([b, v, 6], requires_grad=True, device=output_c2ws.device))
            cam_trans_delta = nn.Parameter(torch.zeros([b, v, 3], requires_grad=True, device=output_c2ws.device))
            opt_params = []
            self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).to(output_c2ws))
            opt_params.append(
                {
                    "params": [cam_rot_delta],
                    "lr": 0.005,
                }
            )
            opt_params.append(
                {
                    "params": [cam_trans_delta],
                    "lr": 0.005,
                }
            )
            pose_optimizer = torch.optim.Adam(opt_params)
            extrinsics = output_c2ws.clone()
            with self.benchmarker.time("optimize"):
                for i in range(self.test_cfg.pose_align_steps):
                    pose_optimizer.zero_grad()
                    dx, drot = cam_trans_delta, cam_rot_delta
                    rot = rotation_6d_to_matrix(
                        drot + self.identity.expand(b, v, -1)
                    )  # (..., 3, 3)

                    transform = torch.eye(4, device=extrinsics.device).repeat((b, v, 1, 1))
                    transform[..., :3, :3] = rot
                    transform[..., :3, 3] = dx

                    new_extrinsics = torch.matmul(extrinsics, transform)
                    output = self.model.decoder.forward(
                        gaussians,
                        new_extrinsics,
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                        # cam_rot_delta=cam_rot_delta,
                        # cam_trans_delta=cam_trans_delta,
                    )

                    # Compute and log loss.
                    total_loss = 0
                    for loss_fn in self.losses:
                        loss = loss_fn.forward(output, batch, gaussians, self.global_step)
                        total_loss = total_loss + loss

                    total_loss.backward()
                    pose_optimizer.step()
                    
        # Render Gaussians.
        output = self.model.decoder.forward(
            gaussians,
            new_extrinsics,
            batch["target"]["intrinsics"],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
        )

        return output

    def on_test_end(self) -> None:
        name = get_cfg()["wandb"]["name"]
        self.benchmarker.dump(self.test_cfg.output_path / name / "benchmark.json")
        self.benchmarker.dump_memory(
            self.test_cfg.output_path / name / "peak_memory.json"
        )
        self.benchmarker.summarize()

    @rank_zero_only
    def validation_step(self, batch, batch_idx, dataloader_idx=0):        
        batch: BatchedExample = self.data_shim(batch)

        if self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {batch['scene']}; "
                f"context = {batch['context']['index'].tolist()}"
            )

        # Render Gaussians.
        b, v, _, h, w = batch["context"]["image"].shape
        assert b == 1
        visualization_dump = {}

        context_image = (batch["context"]["image"] + 1) / 2
        context_images_orig = (batch["context"]["image_orig"] + 1) / 2 if batch["context"]["image_orig"] is not None else None
        occlusion_image = (batch["context"]["occlusion_image"] + 1) / 2 if batch["context"]["occlusion_image"] is not None else None
        occlusion_mask = (batch["context"]["occlusion_mask"] + 1) / 2 if batch["context"]["occlusion_mask"] is not None else None
        # Run the model.
        visualization_dump = None
        if self.train_cfg.occlusion_start_step < self.global_step:
            encoder_output, output = self.model(occlusion_image, self.global_step, visualization_dump=visualization_dump, target_lgt_info=occlusion_image, context_images_orig=occlusion_mask, oth_fldr_image=context_image)
        else:
            encoder_output, output = self.model(context_image, self.global_step, visualization_dump=visualization_dump, target_lgt_info=context_image, context_images_orig=None, oth_fldr_image=context_image)

        depth_dict = encoder_output.depth_dict
        pred_context_pose, distill_infos = encoder_output.pred_context_pose, encoder_output.distill_infos
        infos = encoder_output.infos

        GS_num = infos['voxelize_ratio'] * (h*w*v)
        self.log("val/GS_num", GS_num)

        num_context_views = pred_context_pose['extrinsic'].shape[1]
        num_target_views = batch["target"]["extrinsics"].shape[1]
        rgb_pred = output.color[0].float()
        depth_pred = vis_depth_map(output.depth[0])


        # Compute validation metrics.
        rgb_gt = (batch["context"]["image"][0].float() + 1) / 2
        rgb_gt_orig = (batch["context"]["image_orig"][0].float() + 1) / 2 if batch["context"]["image_orig"] is not None else None
        rgb_gt_occlusion = (batch["context"]["occlusion_image"][0].float() + 1) / 2 if batch["context"]["occlusion_image"] is not None else None
        rgb_gt_mask = (batch["context"]["occlusion_mask"][0].float() + 1) / 2 if batch["context"]["occlusion_mask"] is not None else None

        if infos["segmentation_map"] is not None:
            rgb_gt_segmentation = infos["segmentation_map"][0].float() if infos["segmentation_map"] is not None else None
            rgb_gt_segmentation_logits = infos["segmentation_map_logits"][0].float() if infos["segmentation_map_logits"] is not None else None
        else:
            rgb_gt_segmentation = None
            rgb_gt_segmentation_logits = None

        psnr = compute_psnr(rgb_gt, rgb_pred).mean()
        self.log(f"val/psnr", psnr)
        lpips = compute_lpips(rgb_gt, rgb_pred).mean()
        self.log(f"val/lpips", lpips)
        ssim = compute_ssim(rgb_gt, rgb_pred).mean()
        self.log(f"val/ssim", ssim)

        # depth metrics
        consis_absrel = abs_relative_difference(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
        )
        self.log("val/consis_absrel", consis_absrel.mean())
        
        consis_delta1 = delta1_acc(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
            valid_mask=rearrange(torch.ones_like(output.depth, device=output.depth.device, dtype=torch.bool), "b v h w -> (b v) h w"),
        )
        self.log("val/consis_delta1", consis_delta1.mean())

        diff_map = torch.abs(output.depth - depth_dict['depth'].squeeze(-1))
        self.log("val/consis_mse", diff_map[distill_infos['conf_mask']].mean())

        # Construct comparison image.
        context_img = inverse_normalize(batch["context"]["image"][0])
        context = []
        for i in range(context_img.shape[0]):
            context.append(context_img[i])

        colored_diff_map = vis_depth_map(diff_map[0], near=torch.tensor(1e-4, device=diff_map.device), far=torch.tensor(1.0, device=diff_map.device))
        model_depth_pred = depth_dict["distill_depth"].squeeze(-1)[0]
        model_depth_pred = vis_depth_map(model_depth_pred)

        model_head_depth_pred = depth_dict["depth"].squeeze(-1)[0]
        model_head_depth_pred = vis_depth_map(model_head_depth_pred)

        render_normal = (get_normal_map(output.depth.flatten(0, 1), batch["context"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.
        pred_normal = (get_normal_map(depth_dict['depth'].flatten(0, 1).squeeze(-1), batch["context"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.

        def normalize_image_group(images, method="individual"):
            """
            Normalize images with different strategies:
            - 'individual': Each image normalized to [0,1] (max detail, breaks relative brightness)
            - 'global': All images share same scale (preserves relative brightness)
            - 'clamp': Just clamp to [0,1] without rescaling (preserves original scale)
            """
            if method == "global":
                # Find global min/max across all images in the group
                all_vals = torch.cat([img.flatten() for img in images])
                global_min, global_max = all_vals.min(), all_vals.max()
                return [torch.clamp((img - global_min) / (global_max - global_min + 1e-8), 0, 1) for img in images]
            elif method == "individual":
                # Normalize each image individually to [0,1]
                normalized = []
                for img in images:
                    img_min, img_max = img.min(), img.max()
                    if img_max > img_min:
                        img = (img - img_min) / (img_max - img_min)
                    else:
                        img = torch.zeros_like(img)
                    normalized.append(img)
                return normalized
            else:  # method == "clamp"
                # Just clamp to [0,1] without rescaling
                return [torch.clamp(img, 0, 1) for img in images]

        def safe_normalize_depth(depth_images):
            """Safely normalize depth images to [0,1] range"""
            normalized = []
            for img in depth_images:
                img_min, img_max = img.min(), img.max()
                if img_max > img_min:
                    img = (img - img_min) / (img_max - img_min)
                else:
                    img = torch.zeros_like(img)
                normalized.append(img)
            return normalized

        # Prepare images with appropriate normalization
        rgb_gt_orig_norm = normalize_image_group(rgb_gt_orig, "individual") if rgb_gt_orig is not None else None
        rgb_gt_occlusion_norm = normalize_image_group(rgb_gt_occlusion, "individual") if rgb_gt_occlusion is not None else None
        rgb_gt_mask_norm = normalize_image_group(rgb_gt_mask, "individual") if rgb_gt_mask is not None else None
        # rgb_gt_norm = normalize_image_group(rgb_gt, "individual")  # RGB images should preserve original scale
        # rgb_pred_norm = normalize_image_group(rgb_pred, "individual")
        if rgb_gt_segmentation is not None:
            rgb_gt_segmentation_norm = normalize_image_group(rgb_gt_segmentation, "individual")
            rgb_gt_segmentation_logits_norm = normalize_image_group(rgb_gt_segmentation_logits, "individual")
        else:
            rgb_gt_segmentation_norm = None
            rgb_gt_segmentation_logits_norm = None
        # rgb_gt_norm = normalize_image_group(rgb_gt + rgb_pred, "global")[:len(rgb_gt)]
        # rgb_pred_norm = normalize_image_group(rgb_gt + rgb_pred, "global")[len(rgb_gt):]

        # Convert batch tensors to list of images
        rgb_gt_list = list(rgb_gt)
        rgb_pred_list = list(rgb_pred)
        
        # Normalize with global scaling so GT and prediction share the same brightness scale
        all_rgb = rgb_gt_list + rgb_pred_list
        all_rgb_norm = normalize_image_group(all_rgb, "global")

        # Split back
        rgb_gt_norm = all_rgb_norm[:len(rgb_gt_list)]
        rgb_pred_norm = all_rgb_norm[len(rgb_gt_list):]

        depth_pred_norm = safe_normalize_depth(depth_pred)  # Depth needs individual normalization
        model_head_depth_pred_norm = safe_normalize_depth(model_head_depth_pred)
        model_depth_pred_norm = safe_normalize_depth(model_depth_pred)
        render_normal_norm = normalize_image_group(render_normal, "individual")  # Normals are already in [0,1]
        # pred_head_normal_norm = normalize_image_group(pred_head_normal, "individual")
        pred_normal_norm = normalize_image_group(pred_normal, "individual")

        comparison_images = []
        # if rgb_gt_orig_norm is not None:
        comparison_images.append(add_label(vcat(*rgb_pred_norm), "Target (Prediction)"))
        if rgb_gt_segmentation_norm is not None:
            comparison_images.extend([
                add_label(vcat(*rgb_gt_norm), "Target Ground Truth"),
                add_label(vcat(*rgb_gt_orig_norm), "Target Original"),
                add_label(vcat(*rgb_gt_occlusion_norm), "Target Occlusion"),
                add_label(vcat(*rgb_gt_segmentation_logits_norm), "Segmentation Logits"),
                add_label(vcat(*rgb_gt_segmentation_norm), "Segmentation Map"),
                add_label(vcat(*rgb_gt_mask_norm), "Occlusion Mask"),
                add_label(vcat(*depth_pred_norm), "Depth (Prediction)"),
                add_label(vcat(*model_head_depth_pred_norm), "Depth Head (Prediction)"),
                add_label(vcat(*model_depth_pred_norm), "Depth (VGGT Prediction)"),
            ])
        elif rgb_gt_occlusion_norm is not None and self.global_step > self.train_cfg.occlusion_start_step:
            comparison_images.extend([
                add_label(vcat(*rgb_gt_norm), "Target Ground Truth"),
                add_label(vcat(*rgb_gt_orig_norm), "Target Original"),
                add_label(vcat(*rgb_gt_occlusion_norm), "Target Occlusion"),
                add_label(vcat(*rgb_gt_mask_norm), "Occlusion Mask"),
                add_label(vcat(*depth_pred_norm), "Depth (Prediction)"),
                add_label(vcat(*model_head_depth_pred_norm), "Depth Head (Prediction)"),
                add_label(vcat(*model_depth_pred_norm), "Depth (VGGT Prediction)"),
            ])
        else:
            comparison_images.extend([
                add_label(vcat(*rgb_gt_norm), "Target Ground Truth"),
                add_label(vcat(*rgb_gt_orig_norm), "Target Original"),
                add_label(vcat(*depth_pred_norm), "Depth (Prediction)"),
                add_label(vcat(*model_head_depth_pred_norm), "Depth Head (Prediction)"),
                add_label(vcat(*model_depth_pred_norm), "Depth (VGGT Prediction)"),
            ])

        comparison = hcat(*comparison_images)


        comparison = torch.nn.functional.interpolate(
            comparison.unsqueeze(0), 
            scale_factor=0.5, 
            mode='bicubic', 
            align_corners=False
        ).squeeze(0)
        
        self.logger.log_image(
            "comparison",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            caption=batch["scene"],
        )

        if self.encoder_visualizer is not None:
            for k, image in self.encoder_visualizer.visualize(
                batch["context"], self.global_step
            ).items():
                self.logger.log_image(k, [prep_image(image)], step=self.global_step)

        gc.collect()
        torch.cuda.empty_cache()

    @rank_zero_only
    def render_video_wobble(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            extrinsics = generate_wobble(
                batch["context"]["extrinsics"][:, 0],
                delta * 0.25,
                t,
            )
            intrinsics = repeat(
                batch["context"]["intrinsics"][:, 0],
                "b i j -> b v i j",
                v=t.shape[0],
            )
            return extrinsics, intrinsics

        return self.render_video_generic(batch, trajectory_fn, "wobble", num_frames=60)

    @rank_zero_only
    def render_video_interpolation(self, batch: BatchedExample) -> None:
        _, v, _, _ = batch["context"]["extrinsics"].shape

        def trajectory_fn(t):
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t,
            )
            return extrinsics[None], intrinsics[None]

        return self.render_video_generic(batch, trajectory_fn, "rgb")

    @rank_zero_only
    def render_video_interpolation_exaggerated(self, batch: BatchedExample) -> None:
        # Two views are needed to get the wobble radius.
        _, v, _, _ = batch["context"]["extrinsics"].shape
        if v != 2:
            return

        def trajectory_fn(t):
            origin_a = batch["context"]["extrinsics"][:, 0, :3, 3]
            origin_b = batch["context"]["extrinsics"][:, 1, :3, 3]
            delta = (origin_a - origin_b).norm(dim=-1)
            tf = generate_wobble_transformation(
                delta * 0.5,
                t,
                5,
                scale_radius_with_t=False,
            )
            extrinsics = interpolate_extrinsics(
                batch["context"]["extrinsics"][0, 0],
                (
                    batch["context"]["extrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["extrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            intrinsics = interpolate_intrinsics(
                batch["context"]["intrinsics"][0, 0],
                (
                    batch["context"]["intrinsics"][0, 1]
                    if v == 2
                    else batch["target"]["intrinsics"][0, 0]
                ),
                t * 5 - 2,
            )
            return extrinsics @ tf, intrinsics[None]

        return self.render_video_generic(
            batch,
            trajectory_fn,
            "interpolation_exagerrated",
            num_frames=300,
            smooth=False,
            loop_reverse=False,
        )

    @rank_zero_only
    def render_video_generic(
        self,
        batch: BatchedExample,
        trajectory_fn: None,
        name: str,
        num_frames: int = 30,
        smooth: bool = True,
        loop_reverse: bool = True,
    ) -> None:
        # Render probabilistic estimate of scene.
        encoder_output = self.model.encoder((batch["context"]["image"]+1)/2, self.global_step)
        gaussians, pred_pose_enc_list = encoder_output.gaussians, encoder_output.pred_pose_enc_list

        t = torch.linspace(0, 1, num_frames, dtype=torch.float32, device=self.device)
        if smooth:
            t = (torch.cos(torch.pi * (t + 1)) + 1) / 2

        extrinsics, intrinsics = trajectory_fn(t)

        _, _, _, h, w = batch["context"]["image"].shape

        # TODO: Interpolate near and far planes?
        near = repeat(batch["context"]["near"][:, 0], "b -> b v", v=num_frames)
        far = repeat(batch["context"]["far"][:, 0], "b -> b v", v=num_frames)
        output = self.model.decoder.forward(
            gaussians, extrinsics, intrinsics, near, far, (h, w), "depth"
        )
        images = [
            vcat(rgb, depth)
            for rgb, depth in zip(output.color[0], vis_depth_map(output.depth[0]))
        ]

        video = torch.stack(images)
        video = (video.clip(min=0, max=1) * 255).type(torch.uint8).cpu().numpy()
        if loop_reverse:
            video = pack([video, video[::-1][1:-1]], "* c h w")[0]
        visualizations = {
            f"video/{name}": wandb.Video(video[None], fps=30, format="mp4")
        }
            
        # Since the PyTorch Lightning doesn't support video logging, log to wandb directly.
        try:
            wandb.log(visualizations)
        except Exception:
            assert isinstance(self.logger, LocalLogger)
            for key, value in visualizations.items():
                tensor = value._prepare_video(value.data)
                clip = mpy.ImageSequenceClip(list(tensor), fps=30)
                dir = LOG_PATH / key
                dir.mkdir(exist_ok=True, parents=True)
                clip.write_videofile(
                    str(dir / f"{self.global_step:0>6}.mp4"), logger=None
                )

    def print_preview_metrics(self, metrics: dict[str, float | Tensor], methods: list[str] | None = None, overlap_tag: str | None = None) -> None:
        if getattr(self, "running_metrics", None) is None:
            self.running_metrics = metrics
            self.running_metric_steps = 1
        else:
            s = self.running_metric_steps
            self.running_metrics = {
                k: ((s * v) + metrics[k]) / (s + 1)
                for k, v in self.running_metrics.items()
            }
            self.running_metric_steps += 1

        if overlap_tag is not None:
            if getattr(self, "running_metrics_sub", None) is None:
                self.running_metrics_sub = {overlap_tag: metrics}
                self.running_metric_steps_sub = {overlap_tag: 1}
            elif overlap_tag not in self.running_metrics_sub:
                self.running_metrics_sub[overlap_tag] = metrics
                self.running_metric_steps_sub[overlap_tag] = 1
            else:
                s = self.running_metric_steps_sub[overlap_tag]
                self.running_metrics_sub[overlap_tag] = {k: ((s * v) + metrics[k]) / (s + 1)
                                                         for k, v in self.running_metrics_sub[overlap_tag].items()}
                self.running_metric_steps_sub[overlap_tag] += 1

        metric_list = ["psnr", "lpips", "ssim"]

        def print_metrics(runing_metric, methods=None):
            table = []
            if methods is None:
                methods = ['ours']

            for method in methods:
                row = [
                    f"{runing_metric[f'{metric}_{method}']:.3f}"
                    for metric in metric_list
                ]
                table.append((method, *row))

            headers = ["Method"] + metric_list
            table = tabulate(table, headers)
            print(table)

        print("All Pairs:")
        print_metrics(self.running_metrics, methods)
        if overlap_tag is not None:
            for k, v in self.running_metrics_sub.items():
                print(f"Overlap: {k}")
                print_metrics(v, methods)

    def configure_optimizers(self):
        new_params, new_param_names = [], []
        pretrained_params, pretrained_param_names = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "gaussian_param_head" in name or "interm" in name or "extrinsics_net" in name or "gaussian_adapter" in name or "intrinsics_fuser" in name or "latent_model" in name or "segmentation_model" in name:
                new_params.append(param)
                new_param_names.append(name)
            else:
                pretrained_params.append(param)
                pretrained_param_names.append(name)
        
        with open("new_params.txt", "w") as f:
            for item in new_param_names:
                f.write(str(item) + "\n")

        with open("pretrained_params.txt", "w") as f:
            for item in pretrained_param_names:
                f.write(str(item) + "\n")

        param_dicts = [
            {
                "params": new_params,
                "lr": self.optimizer_cfg.lr,
             },
            {
                "params": pretrained_params,
                "lr": self.optimizer_cfg.lr * self.optimizer_cfg.backbone_lr_multiplier,
            },
        ]
        optimizer = torch.optim.AdamW(param_dicts, lr=self.optimizer_cfg.lr, weight_decay=0.05, betas=(0.9, 0.95))
        warm_up_steps = self.optimizer_cfg.warm_up_steps
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            1 / warm_up_steps,
            1,
            total_iters=warm_up_steps,
        )
        
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=get_cfg()["trainer"]["max_steps"], eta_min=self.optimizer_cfg.lr * 0.1)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm_up, lr_scheduler], milestones=[warm_up_steps])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
