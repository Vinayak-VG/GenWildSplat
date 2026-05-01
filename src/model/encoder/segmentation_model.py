# segmentation_models.py

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------
# Shared blocks
# ------------------------------

# segmentation_models_rect.py

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def interpolate_2d_pos_embed(pos_embed: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """
    Interpolate a learnable 2D positional embedding to a target (H_p, W_p).
    pos_embed: (1, N, D) where N = H0 * W0
    target_hw: (H_p, W_p)
    Returns: (1, H_p*W_p, D)
    """
    B1, N, D = pos_embed.shape
    H0W0 = int(math.sqrt(N))
    # Try to factor N to H0 x W0; fall back to square if unknown
    H0 = H0W0
    W0 = N // H0 if N % H0 == 0 else H0W0
    grid = pos_embed.reshape(1, H0, W0, D).permute(0, 3, 1, 2)  # (1, D, H0, W0)
    grid = F.interpolate(grid, size=target_hw, mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, target_hw[0] * target_hw[1], D)
    return grid


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)                      # (B, D, H//p, W//p)
        Hp, Wp = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)      # (B, N=Hp*Wp, D)
        return x, (Hp, Wp)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        return out


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q = nn.Linear(embed_dim, embed_dim)
        self.k = nn.Linear(embed_dim, embed_dim)
        self.v = nn.Linear(embed_dim, embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q_in, kv_in, attn_mask: Optional[torch.Tensor] = None):
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q(q_in).reshape(B, Nq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k(kv_in).reshape(B, Nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v(kv_in).reshape(B, Nk, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if attn_mask is not None:
            attn = attn.masked_fill(attn_mask == 0, float('-inf'))
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, Nq, D)
        out = self.proj(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class ProgressiveUpsampleDecoder(nn.Module):
    def __init__(self, in_ch, mid_ch=128, out_ch=1, num_ups=4):
        """
        in_ch: channels coming from transformer tokens (embed_dim)
        mid_ch: internal channels during decoding
        out_ch: output channels (1 for binary)
        num_ups: number of 2x upsampling stages from (Hp, Wp) toward (H, W)
                 e.g., p=14 -> 4 stages is a good default; final interpolate matches exact (H, W)
        """
        super().__init__()
        self.in_proj = nn.Conv2d(in_ch, mid_ch, kernel_size=1)
        blocks = []
        for _ in range(num_ups):
            blocks.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(mid_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=False),
            ))
        self.stages = nn.ModuleList(blocks)
        self.head = nn.Conv2d(mid_ch, out_ch, kernel_size=1)

    def forward(self, feat, out_hw):
        """
        feat: (B, D, Hp, Wp) from tokens after LayerNorm and reshape
        out_hw: tuple (H, W) to align exactly at the end
        """
        x = self.in_proj(feat)
        for stage in self.stages:
            x = stage(x)
        logits_tokens = self.head(x)
        logits = F.interpolate(logits_tokens, size=out_hw, mode='bilinear', align_corners=False)
        return logits

# ------------------------------
# Method 1: Single-image segmentation (rectangular)
# ------------------------------

class SingleImageSegmentationTransformer(nn.Module):
    def __init__(
        self,
        patch_size=16,
        in_chans=3,
        embed_dim=256,
        depth=4,
        num_heads=8,
        mlp_ratio=4,
        dropout=0.0,
        pos_init_hw=(14, 14),  # initial grid for learnable pos embed
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        H0, W0 = pos_init_hw
        self.pos_embed = nn.Parameter(torch.zeros(1, H0 * W0, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.seg_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            # nn.Sigmoid(),
        )
        self.patch_size = patch_size
        self.prog_dec = ProgressiveUpsampleDecoder(in_ch=embed_dim, mid_ch=128, out_ch=1, num_ups=3)

    def forward(self, x):
        # x: (B, C, H, W) where H and W are arbitrary
        B, C, H, W = x.shape
        tokens, (Hp, Wp) = self.patch_embed(x)                      # (B, N, D), N=Hp*Wp
        pos = interpolate_2d_pos_embed(self.pos_embed, (Hp, Wp))    # (1, N, D)
        tokens = tokens + pos
        tokens = self.dropout(tokens)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        # patch_logits = self.seg_head(tokens)                        # (B, N, 1)
        # patch_logits = patch_logits.transpose(1, 2).reshape(B, 1, Hp, Wp)
        # logits = F.interpolate(patch_logits, size=(H, W), mode='bilinear', align_corners=False)
        # reshape tokens to feature map
        # feat = tokens.transpose(1, 2).reshape(B, -1, Hp, Wp)  # (B, D, Hp, Wp)
        # tokens: (B, N, D), reshape to (B, D, Hp, Wp) directly without any downsampling
        feat = tokens.transpose(1, 2).reshape(B, -1, Hp, Wp)
        logits = self.prog_dec(feat, out_hw=(H, W))  # (B, 1, H, W)
        return logits


# ------------------------------
# Method 2: Multi-view cross-attention (rectangular)
# ------------------------------

class ViewEmbedding(nn.Module):
    def __init__(self, embed_dim, max_views=32):
        super().__init__()
        self.emb = nn.Embedding(max_views, embed_dim)

    def forward(self, x, view_idx):
        B, N, D = x.shape
        v = self.emb(view_idx).unsqueeze(1).expand(B, N, D)
        return x + v


class MultiViewTransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads=8, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.sa_norm = nn.LayerNorm(embed_dim)
        self.sa = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.sa_norm_kv = nn.LayerNorm(embed_dim)
        self.sa_kv = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ca_norm = nn.LayerNorm(embed_dim)
        self.kv_norm = nn.LayerNorm(embed_dim)
        self.ca = MultiHeadCrossAttention(embed_dim, num_heads, dropout)
        self.ffn_norm = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, q_tokens, kv_tokens):
        x = q_tokens + self.sa(self.sa_norm(q_tokens))
        kv_tokens = kv_tokens + self.sa_kv(self.sa_norm_kv(kv_tokens))
        x = x + self.ca(self.ca_norm(x), self.kv_norm(kv_tokens))
        x = x + self.ffn(self.ffn_norm(x))
        return x, kv_tokens

class MultiViewSegmentationTransformer(nn.Module):
    def __init__(
        self,
        patch_size=16,
        in_chans=3,
        embed_dim=256,
        depth=4,
        num_heads=8,
        mlp_ratio=4,
        dropout=0.0,
        max_views=32,
        pos_init_hw=(14, 14),
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        H0, W0 = pos_init_hw
        self.pos_embed = nn.Parameter(torch.zeros(1, H0 * W0, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.view_embed = ViewEmbedding(embed_dim, max_views=max_views)
        self.blocks = nn.ModuleList([
            MultiViewTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.seg_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            # nn.Sigmoid(),
        )
        self.patch_size = patch_size
        self.prog_dec = ProgressiveUpsampleDecoder(in_ch=embed_dim, mid_ch=128, out_ch=1, num_ups=3)


    def forward(self, x):
        # x: (B, V, H, W, C) with arbitrary H, W
        B, V, H, W, C = x.shape
        x_bchw = x.permute(0, 1, 4, 2, 3).reshape(B * V, C, H, W)     # (B*V, C, H, W)
        tokens, (Hp, Wp) = self.patch_embed(x_bchw)                   # (B*V, N, D)
        pos = interpolate_2d_pos_embed(self.pos_embed, (Hp, Wp))      # (1, N, D)
        tokens = tokens + pos
        # add view ids
        view_ids = torch.arange(V, device=x.device).repeat_interleave(B)  # (B*V,)
        tokens = self.view_embed(tokens, view_ids)
        # group by view
        N, D = tokens.shape[1], tokens.shape[2]
        tokens = tokens.view(B, V, N, D)
        outs = []
        for v in range(V):
            q = tokens[:, v]  # (B, N, D)
            if V == 1:
                kv = q
            else:
                kv = torch.cat([tokens[:, i] for i in range(V) if i != v], dim=1)  # (B, (V-1)*N, D)
            for blk in self.blocks:
                q, kv = blk(q, kv)
            outs.append(q)

        outs = torch.stack(outs, dim=1)                 # (B, V, N, D)
        outs = self.norm(outs)

        logits_views = []
        for v in range(V):
            qv = outs[:, v]                                  # (B, N, D)
            feat_v = qv.transpose(1, 2).reshape(B, -1, Hp, Wp)  # (B, D, Hp, Wp)
            log_v = self.prog_dec(feat_v, out_hw=(H, W))        # (B, 1, H, W)
            logits_views.append(log_v)
        logits = torch.stack(logits_views, dim=1).permute(0, 1, 3, 4, 2)  # (B, V, H, W, 1)
        return logits
    

        # outs = torch.stack(outs, dim=1)                 # (B, V, N, D)
        # outs = self.norm(outs)
        # patch_logits = self.seg_head(outs)              # (B, V, N, 1)
        # patch_logits = patch_logits.permute(0, 1, 3, 2).reshape(B * V, 1, Hp, Wp)
        # logits = F.interpolate(patch_logits, size=(H, W), mode='bilinear', align_corners=False)
        # logits = logits.view(B, V, 1, H, W).permute(0, 1, 3, 4, 2)  # (B, V, H, W, 1)
        # return logits


class BinarySegmentationModel(nn.Module):
    def __init__(
        self,
        method='single',
        patch_size=16,
        in_chans=3,
        embed_dim=256,
        depth=4,
        num_heads=8,
        mlp_ratio=4,
        dropout=0.0,
        max_views=32,
        pos_init_hw=(14, 14),
    ):
        super().__init__()
        self.method = method
        if method == 'single':
            self.core = SingleImageSegmentationTransformer(
                patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
                depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
                dropout=dropout, pos_init_hw=pos_init_hw
            )
        elif method == 'multiview':
            self.core = MultiViewSegmentationTransformer(
                patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
                depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
                dropout=dropout, max_views=max_views, pos_init_hw=pos_init_hw
            )
        else:
            raise ValueError("method must be 'single' or 'multiview'")

    def forward(self, x):
        # x: (B, V, H, W, C)
        B, V, H, W, C = x.shape
        if self.method == 'single':
            xb = x.permute(0, 1, 4, 2, 3).reshape(B * V, C, H, W)
            logits = self.core(xb)                                  # (B*V, 1, H, W)
            logits = logits.view(B, V, 1, H, W).permute(0, 1, 3, 4, 2)
            return logits
        else:
            return self.core(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    import torch
    # from segmentation_models import BinarySegmentationModel

    B, V, H, W, C = 1, 6, 266, 476, 3
    x = torch.randn(B, V, H, W, C).to('cuda')

    model = BinarySegmentationModel(method='single', patch_size=14, embed_dim=256, depth=4, num_heads=8, pos_init_hw=(14, 14)).to(x.device)
    print(f"model params: {sum(p.numel() for p in model.parameters())/1e6}M")
    import time
    start = time.time()
    y = model(x)
    end = time.time()
    print(f"forward time: {end - start:.4f}s")
    print(y.shape)  # (2, 3, 270, 480, 1)

    B, V, H, W, C = 1, 6, 266, 476, 3
    x = torch.randn(B, V, H, W, C).to('cuda')

    model = BinarySegmentationModel(method='multiview', patch_size=14, embed_dim=256, depth=3, num_heads=8, pos_init_hw=(14, 14)).to(x.device)
    print(f"model params: {sum(p.numel() for p in model.parameters())/1e6}M")
    import time
    start = time.time()
    y = model(x)
    end = time.time()
    print(f"forward time: {end - start:.4f}s")
    print(y.shape)  # (2, 4, 270, 480, 1)
