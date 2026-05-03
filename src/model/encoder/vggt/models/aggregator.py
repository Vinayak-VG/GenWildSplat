# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, List, Dict, Any
import numpy as np
from src.model.encoder.vggt.layers import PatchEmbed
from src.model.encoder.vggt.layers.block import Block
from src.model.encoder.vggt.layers.rope import RotaryPositionEmbedding2D, PositionGetter
from src.model.encoder.vggt.layers.vision_transformer import vit_small, vit_base, vit_large, vit_giant2
from src.model.encoder.vggt.models.unets import UNet
import time

logger = logging.getLogger(__name__)

_RESNET_MEAN = [0.485, 0.456, 0.406]
_RESNET_STD = [0.229, 0.224, 0.225]

class GlobalLightingInjection(nn.Module):
    def __init__(self, dim=1024, lighting_dim=16):
        super().__init__()
        # Lighting affects global appearance scaling and shifting
        self.lighting_to_gamma = nn.Sequential(
            nn.Linear(lighting_dim, dim//2),
            nn.ReLU(),
            nn.Linear(dim//2, dim)
        )
        self.lighting_to_beta = nn.Sequential(
            nn.Linear(lighting_dim, dim//2), 
            nn.ReLU(),
            nn.Linear(dim//2, dim)
        )
        
    def forward(self, image_tokens, global_lighting):
        # Generate global modulation parameters
        gamma = self.lighting_to_gamma(global_lighting).unsqueeze(1)  # [B, 1, dim]
        beta = self.lighting_to_beta(global_lighting).unsqueeze(1)    # [B, 1, dim]
        
        # Apply uniform lighting modulation to all patches
        return gamma * image_tokens + beta

class EfficientIntrinsicFusion(nn.Module):
    """Efficient fusion strategy for first experiments"""
    
    def __init__(self, embed_dim=1024, target_size=(128, 128), patch_size=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.target_size = target_size
        self.patch_size = patch_size
        
        # Channel alignment: reduce all to 64 channels first for efficiency
        self.channel_aligners = nn.ModuleList([
            nn.Conv2d(64, 512, 1),     # intrinsics1: keep
            nn.Conv2d(128, 512, 1),    # intrinsics2: reduce
            nn.Conv2d(128, 512, 1),    # intrinsics3: reduce
            nn.Conv2d(256, 512, 1),    # intrinsics4: reduce
            nn.Conv2d(512, 512, 1),    # intrinsics5: reduce
        ])
        
        # Spatial upsampling to target size (128x128)
        self.spatial_aligners = nn.ModuleList([
            nn.Identity(),  # 128x128 → 128x128
            nn.ConvTranspose2d(512, 512, 4, stride=2, padding=1),  # 64x64 → 128x128
            nn.ConvTranspose2d(512, 512, 8, stride=4, padding=2),  # 32x32 → 128x128
            nn.ConvTranspose2d(512, 512, 16, stride=8, padding=4), # 16x16 → 128x128
            nn.ConvTranspose2d(512, 512, 32, stride=16, padding=8) # 8x8 → 128x128
        ])
        
        # Fusion to target channels (512)
        self.fusion_layer = nn.Sequential(
            nn.Conv2d(512 * 5, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        
        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=target_size[0], 
            patch_size=patch_size, 
            in_chans=512, 
            embed_dim=embed_dim
        )
        
        # Cross-attention injection (handles different token counts)
        # self.cross_attention = CrossAttentionInjection(embed_dim)
        
    def forward(self, intrinsic_features):
        """
        intrinsic_features: list of 5 tensors
        image_tokens: [B, N_img, embed_dim] where N_img = (270*480)/(14*14)
        """
        batch_size = intrinsic_features[0].size(0)
        
        # Step 1: Channel alignment
        aligned_channels = []
        for i, (aligner, feature) in enumerate(zip(self.channel_aligners, intrinsic_features)):
            aligned = aligner(feature)
            aligned_channels.append(aligned)
        
        # Step 2: Spatial alignment to 128x128
        aligned_spatial = []
        for aligner, feature in zip(self.spatial_aligners, aligned_channels):
            aligned = aligner(feature)
            aligned_spatial.append(aligned)
        
        # Step 3: Fusion
        concatenated = torch.cat(aligned_spatial, dim=1)  # [B, 320, 128, 128]
        fused_features = self.fusion_layer(concatenated)   # [B, 512, 128, 128]
        
        # Step 4: Convert to patch tokens
        intrinsic_tokens = self.patch_embed(fused_features)  # [B, 64, 1024]
        
        # Step 5: Cross-attention injection
        # enhanced_image_tokens = self.cross_attention(image_tokens, intrinsic_tokens)
        
        return intrinsic_tokens

class PatchEmbed(nn.Module):
    """2D Image to Patch Embedding"""
    def __init__(self, img_size=128, patch_size=14, in_chans=512, embed_dim=1024):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)  # [B, embed_dim, H/patch_size, W/patch_size]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        return x

class CrossAttentionInjection(nn.Module):
    """Cross-attention that handles different token counts"""
    def __init__(self, embed_dim=1024, num_heads=8, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, image_tokens, intrinsic_tokens):
        # Cross-attention: image tokens attend to intrinsic tokens
        img_norm = self.norm1(image_tokens)
        attn_output, _ = self.cross_attn(
            query=img_norm,
            key=intrinsic_tokens,
            value=intrinsic_tokens,
            need_weights=False
        )
        
        # Residual connection
        x = image_tokens + attn_output
        x_norm = self.norm2(x)
        
        # FFN
        ffn_output = self.ffn(x_norm)
        output = x + ffn_output
        
        return output

def preprocess_tensor(batch_tensor):
    """
    batch_tensor: torch.Tensor of shape (B, C, H, W)
    """
    # 1. Resize using bilinear interpolation
    batch_tensor = F.interpolate(batch_tensor, size=(256, 256), mode="bilinear", align_corners=False)
    
    # 2. Normalize (already in tensor format, so no ToTensor needed)
    # scale from [0, 1] or [0, 255] depending on your input
    # If input is [0, 255], convert to [0, 1]
    min_val = batch_tensor.min()
    max_val = batch_tensor.max()
    batch_tensor = (batch_tensor - min_val) / (max_val - min_val)

    if batch_tensor.max() > 1:
        batch_tensor = batch_tensor / 255.0
    
    # 3. Normalize with mean=0.5, std=0.5 for each channel
    mean = torch.tensor([0.5, 0.5, 0.5], device=batch_tensor.device).view(1, -1, 1, 1)
    std  = torch.tensor([0.5, 0.5, 0.5], device=batch_tensor.device).view(1, -1, 1, 1)
    batch_tensor = (batch_tensor - mean) / std
    batch_tensor = batch_tensor.to(dtype=torch.bfloat16)

    return batch_tensor

class Aggregator(nn.Module):
    """
    The Aggregator applies alternating-attention over input frames,
    as described in VGGT: Visual Geometry Grounded Transformer.

    Args:
        img_size (int): Image size in pixels.
        patch_size (int): Size of each patch for PatchEmbed.
        embed_dim (int): Dimension of the token embeddings.
        depth (int): Number of blocks.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of MLP hidden dim to embedding dim.
        num_register_tokens (int): Number of register tokens.
        block_fn (nn.Module): The block type used for attention (Block by default).
        qkv_bias (bool): Whether to include bias in QKV projections.
        proj_bias (bool): Whether to include bias in the output projection.
        ffn_bias (bool): Whether to include bias in MLP layers.
        patch_embed (str): Type of patch embed. e.g., "conv" or "dinov2_vitl14_reg".
        aa_order (list[str]): The order of alternating attention, e.g. ["frame", "global"].
        aa_block_size (int): How many blocks to group under each attention type before switching. If not necessary, set to 1.
        qk_norm (bool): Whether to apply QK normalization.
        rope_freq (int): Base frequency for rotary embedding. -1 to disable.
        init_values (float): Init scale for layer scale.
    """

    def __init__(
        self,
        img_size=518,
        patch_size=14,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        num_register_tokens=4,
        block_fn=Block,
        qkv_bias=True,
        proj_bias=True,
        ffn_bias=True,
        patch_embed="dinov2_vitl14_reg",
        aa_order=["frame", "global"],
        aa_block_size=1,
        qk_norm=True,
        rope_freq=100,
        init_values=0.01,
        use_extrinsics_injection=False,
        use_intrinsics_injection=False,
        use_intrinsics_fusion=False, 
        use_intr_token_concat=False,
        use_ext_token_concat=False,
        use_1024_tgt_extrinsics_projection=False,
        train_latent_model=False,
        data_appearance=False,
    ):
        super().__init__()
        self.use_checkpoint = True
        self.use_extrinsics_injection = use_extrinsics_injection
        self.use_intrinsics_injection = use_intrinsics_injection
        self.use_intrinsics_fusion = use_intrinsics_fusion
        self.use_intr_token_concat = use_intr_token_concat
        self.use_ext_token_concat = use_ext_token_concat
        self.use_1024_tgt_extrinsics_projection = use_1024_tgt_extrinsics_projection
        self.train_latent_model = train_latent_model
        self.data_appearance = data_appearance

        self.__build_patch_embed__(patch_embed, img_size, patch_size, num_register_tokens, embed_dim=embed_dim)

        # Initialize rotary position embedding if frequency > 0
        self.rope = RotaryPositionEmbedding2D(frequency=rope_freq) if rope_freq > 0 else None
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.latent_model = UNet(
        img_resolution=256, in_channels=3, out_channels=3,
        num_blocks_list=[1, 2, 2, 4, 4, 4], attn_resolutions=[0],
        model_channels=32, channel_mult=[1, 2, 4, 4, 8, 16],
        affine_scale=5e-3, light_embed_dim=16
        )
        # Latent-model init weights. Download from
        # https://drive.google.com/file/d/1bb4Up7SNZ9lBTku4LGAJe49wE4bEVlBo/view
        # and place at checkpoint/latent_model.pth.tar (or override with GENWILDSPLAT_LATENT_CKPT).
        # Used at training time; at inference the weights are overwritten by the GenWildSplat checkpoint.
        import os as _os
        latent_ckpt = _os.environ.get("GENWILDSPLAT_LATENT_CKPT", "checkpoint/latent_model.pth.tar")
        if _os.path.exists(latent_ckpt):
            state_dict = torch.load(latent_ckpt, map_location="cpu")["state_dict"]
            if any(k.startswith("module.") for k in state_dict.keys()):
                state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
            self.latent_model.load_state_dict(state_dict, strict=False)
            print("❤️ Latent Model loaded successfully ❤️")
        else:
            print(f"ℹ️ Latent model init weights not found at {latent_ckpt}; relying on the GenWildSplat checkpoint to populate them.")
            
        if self.use_intrinsics_fusion:
            self.intrinsics_fuser = EfficientIntrinsicFusion(
                embed_dim=1024,
                target_size=(128, 128),
                patch_size=16
            )
        else:
            self.intrinsics_fuser = None
        
        if self.use_intrinsics_injection:
            self.intrinsics_injector = CrossAttentionInjection(
                embed_dim=1024,
                num_heads=8
            )
        else:
            self.intrinsics_injector = None

        if self.use_extrinsics_injection:
            self.extrinsics_fuser = GlobalLightingInjection(
                dim=1024,
                lighting_dim=1024
            )

        if self.use_extrinsics_injection or self.use_1024_tgt_extrinsics_projection or self.use_ext_token_concat:
            self.extrinsics_net = nn.Sequential(
                nn.Linear(16, 128),
                nn.ReLU(),
                nn.Linear(128, 1024)
            )

        self.frame_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.global_blocks = nn.ModuleList(
            [
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    init_values=init_values,
                    qk_norm=qk_norm,
                    rope=self.rope,
                )
                for _ in range(depth)
            ]
        )

        self.depth = depth
        self.aa_order = aa_order
        self.patch_size = patch_size
        self.aa_block_size = aa_block_size

        # Validate that depth is divisible by aa_block_size
        if self.depth % self.aa_block_size != 0:
            raise ValueError(f"depth ({depth}) must be divisible by aa_block_size ({aa_block_size})")

        self.aa_block_num = self.depth // self.aa_block_size

        # Note: We have two camera tokens, one for the first frame and one for the rest
        # The same applies for register tokens
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, embed_dim))
        self.register_token = nn.Parameter(torch.randn(1, 2, num_register_tokens, embed_dim))

        # The patch tokens start after the camera and register tokens
        self.patch_start_idx = 1 + num_register_tokens + 64 + 1  # 1 for camera token, num_register_tokens for register tokens, 64 for intrinsics tokens, and 1 for extrinsics token
        # Initialize parameters with small values
        nn.init.normal_(self.camera_token, std=1e-6)
        nn.init.normal_(self.register_token, std=1e-6)

        # Register normalization constants as buffers
        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            self.register_buffer(
                name,
                torch.FloatTensor(value).view(1, 1, 3, 1, 1),
                persistent=False,
            )
    
    def __build_patch_embed__(
        self,
        patch_embed,
        img_size,
        patch_size,
        num_register_tokens,
        interpolate_antialias=True,
        interpolate_offset=0.0,
        block_chunks=0,
        init_values=1.0,
        embed_dim=1024,
    ):
        """
        Build the patch embed layer. If 'conv', we use a
        simple PatchEmbed conv layer. Otherwise, we use a vision transformer.
        """
        
        if "conv" in patch_embed:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        else:
            vit_models = {
                "dinov2_vitl14_reg": vit_large,
                "dinov2_vitb14_reg": vit_base,
                "dinov2_vits14_reg": vit_small,
                "dinov2_vitg2_reg": vit_giant2,
            }

            self.patch_embed = vit_models[patch_embed](
                img_size=img_size,
                patch_size=patch_size,
                num_register_tokens=num_register_tokens,
                interpolate_antialias=interpolate_antialias,
                interpolate_offset=interpolate_offset,
                block_chunks=block_chunks,
                init_values=init_values,
            )

            # Disable gradient updates for mask token
            if hasattr(self.patch_embed, "mask_token"):
                self.patch_embed.mask_token.requires_grad_(False)

    def forward(
        self,
        images: torch.Tensor,
        intermediate_layer_idx: Optional[List[int]] = None,
        target_lgt_info: Optional[torch.Tensor] = None,
        distill: bool = False, occlusion_masks: Optional[torch.Tensor] = None, interpolate_latent: bool = False
    ) -> Tuple[List[torch.Tensor], int]:
        """
        Args:
            images (torch.Tensor): Input images with shape [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width

        Returns:
            (list[torch.Tensor], int):
                The list of outputs from the attention blocks,
                and the patch_start_idx indicating where patch tokens begin.
        """
        B, S, C_in, H, W = images.shape
        B_tgt, S_tgt, C_in_tgt, H_tgt, W_tgt = target_lgt_info.shape

        if C_in != 3:
            raise ValueError(f"Expected 3 input channels, got {C_in}")
        # Normalize images and reshape for patch embed
        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(B * S, C_in, H, W)
        
        target_lgt_info = target_lgt_info.view(B_tgt * S_tgt, C_in_tgt, H_tgt, W_tgt)

        # Reshape to [B*S, C, H, W] for patch embedding
        patch_tokens = self.patch_embed(images)
        
        if distill:
            original_image_patch_tokens = patch_tokens["x_norm_patchtokens"]
            _, P, C = original_image_patch_tokens.shape
            extrinsics_target_gt_proj = None
            # Expand camera and register tokens to match batch size and sequence length
            camera_token = slice_expand_and_flatten(self.camera_token, B, S)
            register_token = slice_expand_and_flatten(self.register_token, B, S)

            # Concatenate special tokens with patch tokens
            tokens = torch.cat([camera_token, register_token, original_image_patch_tokens], dim=1)

            pos = None
            if self.rope is not None:
                pos_image = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)

            if self.patch_start_idx > 0:
                # do not use position embedding for special tokens (camera and register tokens)
                # so set pos to 0 for the special tokens
                pos_image = pos_image + 1
                pos_special = torch.zeros(B * S, self.patch_start_idx - 65, 2).to(images.device).to(pos_image.dtype)  # +1 for extrinsics token
                pos = torch.cat([pos_special, pos_image], dim=1)

            # update P because we added special tokens
            _, P, C = tokens.shape

            frame_idx = 0
            global_idx = 0
            output_list = []
            layer_idx = 0
            
            # Convert intermediate_layer_idx to a set for O(1) lookup
            if intermediate_layer_idx is not None:
                required_layers = set(intermediate_layer_idx)
                # Always include the last layer for camera_head
                required_layers.add(self.depth - 1)

            for _ in range(self.aa_block_num):
                for attn_type in self.aa_order:
                    if attn_type == "frame":
                        tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                            tokens, B, S, P, C, frame_idx, pos=pos
                        )
                    elif attn_type == "global":
                        tokens, global_idx, global_intermediates = self._process_global_attention(
                            tokens, B, S, P, C, global_idx, pos=pos
                        )
                    else:
                        raise ValueError(f"Unknown attention type: {attn_type}")

                if intermediate_layer_idx is not None:
                    for i in range(len(frame_intermediates)):
                        current_layer = layer_idx + i
                        if current_layer in required_layers:
                            # concat frame and global intermediates, [B x S x P x 2C]
                            concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                            output_list.append(concat_inter)
                    layer_idx += self.aa_block_size
                
                else:
                    for i in range(len(frame_intermediates)):
                        # concat frame and global intermediates, [B x S x P x 2C]
                        concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                        output_list.append(concat_inter)
            
            del concat_inter
            del frame_intermediates
            del global_intermediates
            return output_list, self.patch_start_idx - 65

        else:

            with torch.amp.autocast("cuda", enabled=False):
                if self.use_extrinsics_injection or self.use_intrinsics_injection or self.use_intrinsics_fusion:
                    latent_model_image = preprocess_tensor(images)
                    intrinsics_list, extrinsics_list = self.latent_model(latent_model_image, True)
                latent_model_target_gt = preprocess_tensor(target_lgt_info) if target_lgt_info is not None else None
                _, extrinsics_list_target_gt = self.latent_model(latent_model_target_gt, True) if latent_model_target_gt is not None else (None, None)

            if interpolate_latent:
                extrinsics_list_target_gt = extrinsics_list_target_gt.unsqueeze(0).transpose(1, 2)   # shape: (1, 16, 6)
                extrinsics_list_target_gt = F.interpolate(extrinsics_list_target_gt, size=55, mode='linear', align_corners=True)
                extrinsics_list_target_gt = extrinsics_list_target_gt.transpose(1, 2).squeeze(0)
            
            if self.use_intrinsics_injection:
                intrinsics_fused = self.intrinsics_fuser(intrinsics_list)  # [B, 81, 1024]
                image_fused_intrinsics = self.intrinsics_injector(patch_tokens["x_norm_patchtokens"], intrinsics_fused)
            elif self.use_intrinsics_fusion:
                intrinsics_fused = self.intrinsics_fuser(intrinsics_list)
                image_fused_intrinsics = patch_tokens["x_norm_patchtokens"]
            else:
                intrinsics_fused = None
                image_fused_intrinsics = patch_tokens["x_norm_patchtokens"]

            if self.use_extrinsics_injection:
                extrinsics_proj = self.extrinsics_net(extrinsics_list)  # [B, 1024]
                image_fused_intrinsics_extrinsics = self.extrinsics_fuser(
                    image_fused_intrinsics, extrinsics_proj
                )
            elif self.use_ext_token_concat:
                extrinsics_proj = self.extrinsics_net(extrinsics_list)
                image_fused_intrinsics_extrinsics = image_fused_intrinsics
            else:
                extrinsics_proj = None
                image_fused_intrinsics_extrinsics = image_fused_intrinsics

            if self.use_1024_tgt_extrinsics_projection:
                extrinsics_target_gt_proj = self.extrinsics_net(extrinsics_list_target_gt) if extrinsics_list_target_gt is not None else None
            else:
                extrinsics_target_gt_proj = extrinsics_list_target_gt

            patch_tokens["x_norm_patchtokens"] = image_fused_intrinsics_extrinsics
            if self.use_intr_token_concat and not self.use_ext_token_concat:
                patch_tokens["x_norm_patchtokens"] = torch.cat((intrinsics_fused, patch_tokens["x_norm_patchtokens"]), dim=1)  # Concatenate intrinsics
            elif self.use_ext_token_concat and not self.use_intr_token_concat:
                patch_tokens["x_norm_patchtokens"] = torch.cat((extrinsics_proj.unsqueeze(1), patch_tokens["x_norm_patchtokens"]), dim=1)  # Concatenate intrinsics
            elif self.use_intr_token_concat and self.use_ext_token_concat:
                patch_tokens["x_norm_patchtokens"] = torch.cat((extrinsics_proj.unsqueeze(1), intrinsics_fused, patch_tokens["x_norm_patchtokens"]), dim=1)
            else:
                pass

            if isinstance(patch_tokens, dict):
                patch_tokens = patch_tokens["x_norm_patchtokens"]

            _, P, C = patch_tokens.shape

            # Expand camera and register tokens to match batch size and sequence length
            camera_token = slice_expand_and_flatten(self.camera_token, B, S)
            register_token = slice_expand_and_flatten(self.register_token, B, S)

            # Concatenate special tokens with patch tokens
            tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)

            pos = None
            if self.rope is not None:
                pos_image = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
                # Positional embeddings for intrinsics tokens (scaled down)
                if self.use_intr_token_concat:
                    pos_intrinsics = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
                    pos_intrinsics = pos_intrinsics[:, :64, :]  # Adjust for 64 intrinsics tokens

            if self.patch_start_idx > 0:
                # do not use position embedding for special tokens (camera and register tokens)
                # so set pos to 0 for the special tokens
                pos_image = pos_image + 1
                # pos_intrinsics = pos_intrinsics + 1
                if self.use_intr_token_concat and not self.use_ext_token_concat:
                    pos_special = torch.zeros(B * S, self.patch_start_idx - 64 - 1, 2).to(images.device).to(pos_image.dtype)
                    patch_start_idx_new = self.patch_start_idx - 1 # -1 for extrinsics token
                elif self.use_ext_token_concat and not self.use_intr_token_concat:
                    pos_special = torch.zeros(B * S, self.patch_start_idx - 64, 2).to(images.device).to(pos_image.dtype)
                    patch_start_idx_new = self.patch_start_idx - 64 # -64 for intrinsics token
                elif self.use_intr_token_concat and self.use_ext_token_concat:
                    pos_special = torch.zeros(B * S, self.patch_start_idx - 64, 2).to(images.device).to(pos_image.dtype)
                    patch_start_idx_new = self.patch_start_idx # no change
                else:
                    pos_special = torch.zeros(B * S, self.patch_start_idx - 64 - 1, 2).to(images.device).to(pos_image.dtype)  # +1 for extrinsics token
                    patch_start_idx_new = self.patch_start_idx - 64 - 1 # -64 for intrinsics token, -1 for extrinsics token

                if self.use_intr_token_concat:
                    pos = torch.cat([pos_special, pos_intrinsics, pos_image], dim=1)
                else:
                    pos = torch.cat([pos_special, pos_image], dim=1)

            # update P because we added special tokens
            _, P, C = tokens.shape

            frame_idx = 0
            global_idx = 0
            output_list = []
            layer_idx = 0
            
            # Convert intermediate_layer_idx to a set for O(1) lookup
            if intermediate_layer_idx is not None:
                required_layers = set(intermediate_layer_idx)
                # Always include the last layer for camera_head
                required_layers.add(self.depth - 1)

            for _ in range(self.aa_block_num):
                for attn_type in self.aa_order:
                    if attn_type == "frame":
                        tokens, frame_idx, frame_intermediates = self._process_frame_attention(
                            tokens, B, S, P, C, frame_idx, pos=pos
                        )
                    elif attn_type == "global":
                        tokens, global_idx, global_intermediates = self._process_global_attention(
                            tokens, B, S, P, C, global_idx, pos=pos
                        )
                    else:
                        raise ValueError(f"Unknown attention type: {attn_type}")

                if intermediate_layer_idx is not None:
                    for i in range(len(frame_intermediates)):
                        current_layer = layer_idx + i
                        if current_layer in required_layers:
                            # concat frame and global intermediates, [B x S x P x 2C]
                            concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                            output_list.append(concat_inter)
                    layer_idx += self.aa_block_size
                
                else:
                    for i in range(len(frame_intermediates)):
                        # concat frame and global intermediates, [B x S x P x 2C]
                        concat_inter = torch.cat([frame_intermediates[i], global_intermediates[i]], dim=-1)
                        output_list.append(concat_inter)
            
            del concat_inter
            del frame_intermediates
            del global_intermediates
            return output_list, patch_start_idx_new, extrinsics_target_gt_proj, None

    def _process_frame_attention(self, tokens, B, S, P, C, frame_idx, pos=None):
        """
        Process frame attention blocks. We keep tokens in shape (B*S, P, C).
        """
        # If needed, reshape tokens or positions:
        if tokens.shape != (B * S, P, C):
            tokens = tokens.view(B, S, P, C).view(B * S, P, C)

        if pos is not None and pos.shape != (B * S, P, 2):
            pos = pos.view(B, S, P, 2).view(B * S, P, 2)

        intermediates = []
        
        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.use_checkpoint:
                tokens = torch.utils.checkpoint.checkpoint(
                    self.frame_blocks[frame_idx],
                    tokens,
                    pos,
                    use_reentrant=False,
                )
            else:
                tokens = self.frame_blocks[frame_idx](tokens, pos=pos)
            frame_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, frame_idx, intermediates

    def _process_global_attention(self, tokens, B, S, P, C, global_idx, pos=None):
        """
        Process global attention blocks. We keep tokens in shape (B, S*P, C).
        """
        if tokens.shape != (B, S * P, C):
            tokens = tokens.view(B, S, P, C).view(B, S * P, C)

        if pos is not None and pos.shape != (B, S * P, 2):
            pos = pos.view(B, S, P, 2).view(B, S * P, 2)

        intermediates = []
        
        # by default, self.aa_block_size=1, which processes one block at a time
        for _ in range(self.aa_block_size):
            if self.use_checkpoint:
                tokens = torch.utils.checkpoint.checkpoint(
                    self.global_blocks[global_idx],
                    tokens,
                    pos,
                    use_reentrant=False,
                )
            else:
                tokens = self.global_blocks[global_idx](tokens, pos=pos)
            global_idx += 1
            intermediates.append(tokens.view(B, S, P, C))

        return tokens, global_idx, intermediates


def slice_expand_and_flatten(token_tensor, B, S):
    """
    Processes specialized tokens with shape (1, 2, X, C) for multi-frame processing:
    1) Uses the first position (index=0) for the first frame only
    2) Uses the second position (index=1) for all remaining frames (S-1 frames)
    3) Expands both to match batch size B
    4) Concatenates to form (B, S, X, C) where each sequence has 1 first-position token
       followed by (S-1) second-position tokens
    5) Flattens to (B*S, X, C) for processing

    Returns:
        torch.Tensor: Processed tokens with shape (B*S, X, C)
    """

    # Slice out the "query" tokens => shape (1, 1, ...)
    query = token_tensor[:, 0:1, ...].expand(B, 1, *token_tensor.shape[2:])
    # Slice out the "other" tokens => shape (1, S-1, ...)
    others = token_tensor[:, 1:, ...].expand(B, S - 1, *token_tensor.shape[2:])
    # Concatenate => shape (B, S, ...)
    combined = torch.cat([query, others], dim=1)

    # Finally flatten => shape (B*S, ...)
    combined = combined.view(B * S, *combined.shape[2:])
    return combined
