from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from jaxtyping import Float
from torch import Tensor, nn

from src.geometry.projection import get_world_rays
from src.misc.sh_rotation import rotate_sh
from .gaussians import build_covariance
import time
from ...types import Gaussians
import gc
from torch.utils.checkpoint import checkpoint
from torch.utils.checkpoint import checkpoint_sequential

class LightDecoupling(nn.Module):
    def __init__(self, use_1024_tgt_extrinsics_projection, use_predict_app_embeds, sh_transform_arch="mlp", sh_degree=4):
        super().__init__()
        feat_in = 3 * (sh_degree + 1)**2  # 75
        feat_dim = feat_in
        
        # Calculate input feature dimensions
        if use_1024_tgt_extrinsics_projection:
            light_dim = 1024
            feat_dim = 1024 + feat_dim
        else:
            light_dim = 16
            feat_dim = 16 + feat_dim
            
        if use_predict_app_embeds:
            app_dim = 30
            feat_dim = app_dim + feat_dim

        self.base_cond_dim = feat_in + light_dim + app_dim if use_predict_app_embeds else feat_in + light_dim

        self.use_predict_app_embeds = use_predict_app_embeds
        self.sh_transform_arch = sh_transform_arch
        self.light_dim = light_dim
        self.feat_in = feat_in
        
        # Initialize architecture based on sh_transform_arch
        if sh_transform_arch == "adain":
            self._init_adain_arch(light_dim, feat_in)
        elif sh_transform_arch == "residual":
            self._init_residual_arch(feat_dim, feat_in)
        elif sh_transform_arch == "huge_mlp":
            self._init_huge_mlp_arch(feat_dim, feat_in)
        elif sh_transform_arch == "mlp":
            self._init_normal_mlp_arch(feat_dim, feat_in)
    
    def _init_adain_arch(self, light_dim, feat_in):
        """Initialize AdaIN-style architecture"""
    
        self.affine_head = nn.Sequential(
            nn.Linear(self.base_cond_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2 * feat_in)
        )
        # Small initial outputs → identity-like behavior
        self.output_scale = 0.01
        

    def _init_residual_arch(self, feat_dim, feat_in):
        """Initialize residual connection architecture"""

        self.transform_mlp = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(64, feat_in),
        )
        
        # Learnable scaling parameter initialized to 0 for identity start
        self.residual_scale = nn.Parameter(torch.zeros(1))
        
        # Initialize final layer with zeros for identity start
        nn.init.zeros_(self.transform_mlp[-1].weight)
        nn.init.zeros_(self.transform_mlp[-1].bias)
    
    def _init_huge_mlp_arch(self, feat_dim, feat_in):
        """Initialize huge MLP architecture (original)"""
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(512, 512),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(256, feat_in),
        )
    
    def _init_normal_mlp_arch(self, feat_dim, feat_in):
        """Initialize normal MLP architecture (original)"""
        self.mlp = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            # nn.Dropout(0.1),
            nn.Linear(64, feat_in),
        )
        # self.mlp = self.mlp.to(torch.cuda.current_device())

    def _apply_adain_transform(self, color_chunk, lgt_chunk, app_chunk=None):
        """Apply AdaIN-style transformation"""
        B, Nc, feat_in = color_chunk.shape
        if self.use_predict_app_embeds and app_chunk is not None:
            combined_input = torch.cat((color_chunk, lgt_chunk, app_chunk), dim=-1)
        else:
            combined_input = torch.cat((color_chunk, lgt_chunk), dim=-1)
        
        out = checkpoint(self.affine_head, combined_input) * self.output_scale  # (B, Nc, 2*feat_in)
        offset, mul = torch.split(out, [self.feat_in, self.feat_in], dim=-1)  # (B,Nc,feat_in) each

        transformed = color_chunk * (1 + mul) + offset  # start near identity since mul ~ 0 and offset ~ 0

        return transformed
    
    def _apply_residual_transform(self, color_chunk, lgt_chunk, app_chunk=None):
        """Apply residual transformation"""
        # Prepare input features
        if self.use_predict_app_embeds and app_chunk is not None:
            combined_input = torch.cat((color_chunk, lgt_chunk, app_chunk), dim=-1)
        else:
            combined_input = torch.cat((color_chunk, lgt_chunk), dim=-1)
        
        # Get residual transformation
        residual = checkpoint(self.transform_mlp, combined_input)
        
        # Apply learnable scaling and add to original
        transformed = color_chunk + self.residual_scale * residual
        
        return transformed
    
    def _apply_mlp_transform(self, color_chunk, lgt_chunk, app_chunk=None):
        """Apply original MLP transformation"""
        if self.use_predict_app_embeds and app_chunk is not None:
            combined_input = torch.cat((color_chunk, lgt_chunk, app_chunk), dim=-1)
        else:
            combined_input = torch.cat((color_chunk, lgt_chunk), dim=-1)
        
        # transformed = checkpoint_sequential(self.mlp, 1, combined_input)
        transformed = checkpoint(self.mlp, combined_input)
        # transformed = self.mlp(combined_input)
        return transformed

    def forward(self, lgt_embed, app_embed, color, chunk_voxels=10000):
        B_color, N, feat_dims, sh_coeff_num = color.shape  # B_color=1
        B, D_lgt = lgt_embed.shape
        V = B // B_color

        # Prepare output buffer
        output = torch.empty((B_color, V, N, feat_dims, sh_coeff_num),
                            device=color.device, dtype=color.dtype)

        for start in range(0, N, chunk_voxels):
            end = min(start + chunk_voxels, N)
            Nc = end - start

            # Slice chunk
            device = color.device
            color_chunk = color[:, start:end]         # (1, Nc, F, S)
            if self.use_predict_app_embeds:
                app_chunk = app_embed[:, start:end].to(device)   # (1, Nc, D_app)
            else:
                app_chunk = None

            # Flatten color
            original_color_chunk = color_chunk.reshape(B_color, Nc, -1)  # (1, Nc, F*S)

            
            # Expand across batch
            try:
                if self.use_predict_app_embeds and app_chunk is not None:
                    app_chunk = app_chunk.expand(B, -1, -1)    # (B, Nc, D_app)
                color_chunk = original_color_chunk.expand(B, -1, -1)  # (B, Nc, F*S)
            except RuntimeError:
                if self.use_predict_app_embeds and app_chunk is not None:
                    app_chunk = app_chunk.repeat(V, 1, 1).to(device)
                color_chunk = original_color_chunk.repeat(V, 1, 1)

            # Expand lighting
            lgt_chunk = lgt_embed.unsqueeze(1).expand(-1, Nc, -1)

            # Apply transformation based on architecture
            if self.sh_transform_arch == "adain":
                transformed = self._apply_adain_transform(color_chunk, lgt_chunk, app_chunk)
            elif self.sh_transform_arch == "residual":
                transformed = self._apply_residual_transform(color_chunk, lgt_chunk, app_chunk)
            else:  # "huge_mlp" or "mlp"
                transformed = self._apply_mlp_transform(color_chunk, lgt_chunk, app_chunk)
            
            # Reshape output
            transformed = transformed.reshape(B_color, V, Nc, feat_dims, sh_coeff_num)

            # Write to output buffer
            output[:, :, start:end] = transformed

            # Free intermediates
            del color_chunk, app_chunk, lgt_chunk, transformed

        return output


@dataclass
class GaussianAdapterCfg:
    gaussian_scale_min: float
    gaussian_scale_max: float
    sh_degree: int

class GaussianAdapter(nn.Module):
    cfg: GaussianAdapterCfg

    def __init__(self, cfg: GaussianAdapterCfg):
        super().__init__()
        self.cfg = cfg

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )
        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    def forward(
        self,
        extrinsics,
        intrinsics,
        coordinates,
        depths,
        opacities,
        raw_gaussians,
        image_shape: tuple[int, int],
        eps: float = 1e-8,
    ) -> Gaussians:
        device = extrinsics.device
        scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)
        
        # Map scale features to valid scale range.
        scale_min = self.cfg.gaussian_scale_min
        scale_max = self.cfg.gaussian_scale_max
        scales = scale_min + (scale_max - scale_min) * scales.sigmoid()
        h, w = image_shape
        pixel_size = 1 / torch.tensor((w, h), dtype=torch.float32, device=device)
        multiplier = self.get_scale_multiplier(intrinsics, pixel_size)
        scales = scales * depths[..., None] * multiplier[..., None]

        # Normalize the quaternion features to yield a valid quaternion.
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        # Create world-space covariance matrices.
        covariances = build_covariance(scales, rotations)
        c2w_rotations = extrinsics[..., :3, :3]
        covariances = c2w_rotations @ covariances @ c2w_rotations.transpose(-1, -2)

        # Compute Gaussian means.
        origins, directions = get_world_rays(coordinates, extrinsics, intrinsics)
        means = origins + directions * depths[..., None]

        return Gaussians(
            means=means,
            covariances=covariances,
            # harmonics=rotate_sh(sh, c2w_rotations[..., None, :, :]),
            harmonics=sh,
            opacities=opacities,
            # Note: These aren't yet rotated into world space, but they're only used for
            # exporting Gaussians to ply files. This needs to be fixed...
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
        )
        
    def get_scale_multiplier(
        self,
        intrinsics = None,
        pixel_size = None,
        multiplier: float = 0.1,
    ) -> Float[Tensor, " *batch"]:
        xy_multipliers = multiplier * einsum(
            intrinsics[..., :2, :2].inverse(),
            pixel_size,
            "... i j, j -> ... i",
        )
        return xy_multipliers.sum(dim=-1)

    @property
    def d_sh(self) -> int:
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        # Base dimensions: scales(3) + rotations(4) + sh(3 * d_sh)
        base_dim = 7 + 3 * self.d_sh
        if hasattr(self, 'lumigauss_model') and self.lumigauss_model:
            return base_dim - 3 * self.d_sh + 3 + (self.cfg.sh_degree + 1)**2
        # Check if this is a UnifiedGaussianAdapter with app embeds
        if hasattr(self, 'use_predict_app_embeds') and self.use_predict_app_embeds:
            return base_dim + 30
        return base_dim

class UnifiedGaussianAdapter(GaussianAdapter):
    def __init__(self, cfg: GaussianAdapterCfg, use_1024_tgt_extrinsics_projection, use_predict_app_embeds, data_appearance, sh_transform_arch="mlp", lumigauss_model=False, use_lumigauss_reg_loss=False):
        super().__init__(cfg)
        self.sh_degree = self.cfg.sh_degree
        if data_appearance and not lumigauss_model:
            self.sh_color_transformer = LightDecoupling(use_1024_tgt_extrinsics_projection, use_predict_app_embeds, sh_transform_arch, sh_degree=self.sh_degree) #.to("cuda")

        self.use_predict_app_embeds = use_predict_app_embeds
        self.data_appearance = data_appearance
        self.lumigauss_model = lumigauss_model
        self.use_lumigauss_reg_loss = use_lumigauss_reg_loss

    def forward(
        self,
        means,
        # levels: Float[Tensor, "*#batch"],
        depths,
        opacities,
        raw_gaussians,
        eps: float = 1e-8,
        intrinsics = None,
        coordinates = None,
        context_gt_lgt_embeds = None,
    ) -> Gaussians:
        if self.use_predict_app_embeds:
            scales, rotations, sh, app_embed = raw_gaussians.split((3, 4, 3 * self.d_sh, 30), dim=-1)
        elif self.lumigauss_model:
            scales, rotations, albedo, radiance_transfer = raw_gaussians.split((3, 4, 3, (self.sh_degree + 1)**2), dim=-1)
        else:
            scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)
            app_embed = None
        scales = 0.001 * F.softplus(scales)
        scales = scales.clamp_max(0.3)
        
        # Normalize the quaternion features to yield a valid quaternion.
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
        if self.data_appearance and not self.lumigauss_model:
            sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
            sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask
            transformed_sh = self.sh_color_transformer(
                context_gt_lgt_embeds, app_embed, sh
            )
        elif self.lumigauss_model:
            B_color, N, _ = albedo.shape  # B_color=1
            B, D_lgt = context_gt_lgt_embeds.shape
            V = B // B_color
            try:
                albedo = albedo.expand(B, -1, -1)  # (B, Nc, F*S)
                radiance_transfer = radiance_transfer.expand(B, -1, -1)
            except RuntimeError:
                albedo = albedo.repeat(V, 1, 1)
                radiance_transfer = radiance_transfer.repeat(V, 1, 1)
            context_gt_lgt_embeds = context_gt_lgt_embeds.unsqueeze(1).expand(-1, N, -1)
            context_gt_lgt_embeds = context_gt_lgt_embeds.reshape(B, N, 3, (self.sh_degree + 1)**2)

            albedo_sh = albedo.reshape(B_color, V, N, 3, 1)
            transformed_sh = torch.einsum('bncr,bnr->bnc', context_gt_lgt_embeds.to(torch.float32), radiance_transfer.to(torch.float32))
            transformed_sh = transformed_sh * albedo
            transformed_sh = transformed_sh.reshape(B_color, V, N, 3, 1)

            transformed_sh = torch.cat((transformed_sh, albedo_sh), dim=-2)
        else:
            sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
            sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask
            transformed_sh = sh
        covariances = build_covariance(scales, rotations)
        if self.lumigauss_model:
            if self.use_lumigauss_reg_loss:
                return Gaussians(
                    means=means.float(),
                    # levels=levels.int(),
                    covariances=covariances.float(),
                    harmonics=transformed_sh.float(),
                    opacities=opacities.float(),
                    scales=scales.float(),
                    rotations=rotations.float(),
                ), radiance_transfer_sh, environment_sh
            else:
                return Gaussians(
                    means=means.float(),
                    # levels=levels.int(),
                    covariances=covariances.float(),
                    harmonics=transformed_sh.float(),
                    opacities=opacities.float(),
                    scales=scales.float(),
                    rotations=rotations.float(),
                ), None, None
        else:
            return Gaussians(
                means=means.float(),
                # levels=levels.int(),
                covariances=covariances.float(),
                harmonics=transformed_sh.float(),
                opacities=opacities.float(),
                scales=scales.float(),
                rotations=rotations.float(),
            )

class Unet3dGaussianAdapter(GaussianAdapter):
    def forward(
        self,
        means,
        depths,
        opacities,
        raw_gaussians,
        eps: float = 1e-8,
        intrinsics = None,
        coordinates = None,
    ) -> Gaussians:
        scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)
        
        scales = 0.001 * F.softplus(scales)
        scales = scales.clamp_max(0.3)
        
        # Normalize the quaternion features to yield a valid quaternion.
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)
        
        sh = rearrange(sh, "... (xyz d_sh) -> ... xyz d_sh", xyz=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask

        covariances = build_covariance(scales, rotations)
        
        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=sh,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
        )

