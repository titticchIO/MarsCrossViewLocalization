from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class MCVNConfig:
    image_size: int = 400
    patch_size: int = 16
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    fim_stages: int = 4
    pretrained_vit: bool = True
    model_name: str = "vit_base_patch16_224"
    drop_path_rate: float = 0.0


def _variant_config(name: str, image_size: int, pretrained: bool, drop_path_rate: float = 0.0) -> MCVNConfig:
    normalized = name.lower()
    if normalized in {"mcvn_b", "mcvn-base", "base"}:
        return MCVNConfig(
            image_size=image_size,
            embed_dim=768,
            depth=12,
            num_heads=12,
            model_name="vit_base_patch16_224",
            pretrained_vit=pretrained,
            drop_path_rate=drop_path_rate,
        )
    if normalized in {"mcvn_s", "mcvn-small", "small"}:
        return MCVNConfig(
            image_size=image_size,
            embed_dim=384,
            depth=12,
            num_heads=6,
            model_name="vit_small_patch16_224",
            pretrained_vit=pretrained,
            drop_path_rate=drop_path_rate,
        )
    if normalized in {"mcvn_tiny", "tiny", "debug"}:
        return MCVNConfig(
            image_size=image_size,
            embed_dim=192,
            depth=4,
            num_heads=3,
            model_name="vit_tiny_patch16_224",
            pretrained_vit=False,
            drop_path_rate=drop_path_rate,
        )
    raise ValueError("model must be one of: mcvn_b, mcvn_s, mcvn_tiny")


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, groups: int = 1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )


class DepthwiseMultiKernel(nn.Module):
    """Depth-wise convolution groups with different receptive fields, matching MSFPS spirit."""

    def __init__(self, channels: int, kernels: tuple[int, ...] = (3, 5, 7, 9)) -> None:
        super().__init__()
        self.kernels = kernels
        chunks = [channels // len(kernels)] * len(kernels)
        chunks[-1] += channels - sum(chunks)
        self.chunks = chunks
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(chunk, chunk, kernel, padding=kernel // 2, groups=chunk, bias=False)
                for chunk, kernel in zip(chunks, kernels)
            ]
        )
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = torch.split(x, self.chunks, dim=1)
        out = torch.cat([conv(part) for conv, part in zip(self.convs, parts)], dim=1)
        return F.gelu(self.norm(out))


class MSFPS(nn.Module):
    """Multi-scale feature pyramid branch: produces 1/8, 1/16 and 1/32 features."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        stem_dim = max(64, embed_dim // 4)
        mid_dim = max(96, embed_dim // 2)
        self.stem = nn.Sequential(
            ConvBNAct(3, stem_dim // 2, 3, stride=2),
            ConvBNAct(stem_dim // 2, stem_dim // 2, 3, stride=1),
            ConvBNAct(stem_dim // 2, stem_dim, 3, stride=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.to_1_8 = ConvBNAct(stem_dim, mid_dim, 3, stride=2)
        self.to_1_16 = ConvBNAct(mid_dim, embed_dim, 3, stride=2)
        self.to_1_32 = ConvBNAct(embed_dim, embed_dim, 3, stride=2)
        self.proj_1_8 = nn.Sequential(nn.Conv2d(mid_dim, embed_dim, 1), DepthwiseMultiKernel(embed_dim))
        self.proj_1_16 = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 1), DepthwiseMultiKernel(embed_dim))
        self.proj_1_32 = nn.Sequential(nn.Conv2d(embed_dim, embed_dim, 1), DepthwiseMultiKernel(embed_dim))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        f1 = self.to_1_8(x)
        f2 = self.to_1_16(f1)
        f3 = self.to_1_32(f2)
        return self.proj_1_8(f1), self.proj_1_16(f2), self.proj_1_32(f3)


class FIM(nn.Module):
    """Feature Interaction Module between ViT tokens and CNN pyramid features."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        hidden = int(embed_dim * mlp_ratio)
        self.vit_ffn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )
        self.cnn_update = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 1),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, 1),
        )

    def forward(
        self,
        vit_tokens: torch.Tensor,
        spatial_hw: tuple[int, int],
        cnn_feats: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        bsz, _, channels = vit_tokens.shape
        height, width = spatial_hw
        f1, f2, f3 = cnn_feats
        vit_map = vit_tokens.transpose(1, 2).reshape(bsz, channels, height, width)
        f1_to_vit = F.interpolate(f1, size=(height, width), mode="bilinear", align_corners=False)
        f3_to_vit = F.interpolate(f3, size=(height, width), mode="bilinear", align_corners=False)
        fused_map = vit_map + f2 + f1_to_vit + f3_to_vit
        fused_tokens = fused_map.flatten(2).transpose(1, 2)
        attended, _ = self.attn(self.norm(fused_tokens), self.norm(fused_tokens), self.norm(fused_tokens), need_weights=False)
        vit_tokens = vit_tokens + self.vit_ffn(attended)

        update = self.cnn_update(fused_map)
        f1 = f1 + F.interpolate(update, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f2 = f2 + update
        f3 = f3 + F.interpolate(update, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        return vit_tokens, (f1, f2, f3)


class MCVN(nn.Module):
    """Mars Cross-View Network: ViT branch + MSFPS + FIM, dense feature output."""

    def __init__(
        self,
        model: str = "mcvn_b",
        image_size: int = 400,
        pretrained_vit: bool = True,
        config: MCVNConfig | None = None,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.config = config or _variant_config(
            model, image_size=image_size, pretrained=pretrained_vit, drop_path_rate=drop_path_rate
        )
        self._frozen_vit_blocks = 0
        if self.config.depth % self.config.fim_stages != 0:
            raise ValueError("ViT depth must be divisible by fim_stages.")
        try:
            import timm
        except ImportError as exc:
            raise ImportError("MCVN requires timm. Install requirements.txt first.") from exc

        self.vit = timm.create_model(
            self.config.model_name,
            pretrained=self.config.pretrained_vit,
            img_size=self.config.image_size,
            num_classes=0,
            global_pool="",
            drop_path_rate=self.config.drop_path_rate,
        )
        self.msfps = MSFPS(self.config.embed_dim)
        blocks_per_stage = self.config.depth // self.config.fim_stages
        self.stage_slices = [
            (stage * blocks_per_stage, (stage + 1) * blocks_per_stage)
            for stage in range(self.config.fim_stages)
        ]
        self.fims = nn.ModuleList(
            [FIM(self.config.embed_dim, self.config.num_heads, self.config.mlp_ratio) for _ in self.stage_slices]
        )
        self.output_norm = nn.LayerNorm(self.config.embed_dim)

    @property
    def feature_dim(self) -> int:
        return self.config.embed_dim

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        bsz = x.shape[0]
        cnn_feats = self.msfps(x)
        x_tokens = self.vit.patch_embed(x)
        spatial_hw = self.vit.patch_embed.grid_size
        cls_token = self.vit.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat((cls_token, x_tokens), dim=1)
        tokens = self.vit.pos_drop(tokens + self.vit.pos_embed)

        for fim, (start, end) in zip(self.fims, self.stage_slices):
            for block in self.vit.blocks[start:end]:
                tokens = block(tokens)
            cls, patch_tokens = tokens[:, :1], tokens[:, 1:]
            patch_tokens, cnn_feats = fim(patch_tokens, spatial_hw, cnn_feats)
            tokens = torch.cat([cls, patch_tokens], dim=1)

        tokens = self.vit.norm(tokens)
        cls_token = tokens[:, 0]
        patch_tokens = self.output_norm(tokens[:, 1:])
        height, width = spatial_hw
        dense = patch_tokens.transpose(1, 2).reshape(bsz, self.feature_dim, height, width)
        dense = F.normalize(dense, p=2, dim=1)
        pooled = F.normalize(dense.mean(dim=(2, 3)), p=2, dim=1)
        return {
            "dense": dense,
            "pooled": pooled,
            "cls": F.normalize(cls_token, p=2, dim=1),
            "cnn_1_8": cnn_feats[0],
            "cnn_1_16": cnn_feats[1],
            "cnn_1_32": cnn_feats[2],
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["dense"]  # type: ignore[return-value]

    def freeze_vit_blocks(self, num_blocks: int) -> None:
        """Freeze the ViT stem and the first ``num_blocks`` transformer blocks.

        The MSFPS CNN branch, the FIM fusion modules and the remaining ViT
        blocks stay trainable. This mirrors the partial fine-tuning used for the
        earlier Siamese backbone and is the strongest lever against overfitting
        on the small ORR dataset. Frozen modules are also kept in ``eval()``
        during training (see :meth:`train`) so stochastic depth is not applied to
        layers we never update.
        """
        self._frozen_vit_blocks = max(0, min(int(num_blocks), len(self.vit.blocks)))
        if self._frozen_vit_blocks <= 0:
            return
        self.vit.cls_token.requires_grad_(False)
        self.vit.pos_embed.requires_grad_(False)
        for param in self.vit.patch_embed.parameters():
            param.requires_grad_(False)
        for block in self.vit.blocks[: self._frozen_vit_blocks]:
            for param in block.parameters():
                param.requires_grad_(False)

    def train(self, mode: bool = True) -> "MCVN":
        super().train(mode)
        if mode and self._frozen_vit_blocks > 0:
            self.vit.patch_embed.eval()
            for block in self.vit.blocks[: self._frozen_vit_blocks]:
                block.eval()
        return self


class DinoDenseEncoder(nn.Module):
    """Frozen DINOv2 backbone with a small trainable projection head.

    Designed for cross-region generalization: the backbone stays frozen so the
    trainable capacity (a 1x1-conv head) is too small to memorize region-specific
    texture statistics. Exposes the same ``forward_features`` contract as MCVN
    (an L2-normalized "dense" map plus a "pooled" vector), so it plugs into the
    existing masked_dense_cosine training and sliding-window evaluation.
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        image_size: int = 392,
        out_dim: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as exc:
            raise ImportError("DinoDenseEncoder requires timm. Install requirements.txt first.") from exc
        self.image_size = int(image_size)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            img_size=self.image_size,
            num_classes=0,
            global_pool="",
        )
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.backbone.eval()
        patch = self.backbone.patch_embed.patch_size
        self.patch_size = patch[0] if isinstance(patch, (tuple, list)) else int(patch)
        if self.image_size % self.patch_size != 0:
            raise ValueError(f"image_size {self.image_size} must be divisible by patch size {self.patch_size}.")
        self.grid = self.image_size // self.patch_size
        feat_dim = self.backbone.embed_dim
        self.head = nn.Sequential(
            nn.Conv2d(feat_dim, feat_dim, 1),
            nn.GELU(),
            nn.Conv2d(feat_dim, out_dim, 1),
        )

    @property
    def feature_dim(self) -> int:
        return self.head[-1].out_channels

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            tokens = self.backbone.forward_features(x)
        patch_tokens = tokens[:, self.backbone.num_prefix_tokens :]
        bsz = x.shape[0]
        dense = patch_tokens.transpose(1, 2).reshape(bsz, -1, self.grid, self.grid)
        dense = self.head(dense.float())
        dense = F.normalize(dense, p=2, dim=1)
        pooled = F.normalize(dense.mean(dim=(2, 3)), p=2, dim=1)
        return {"dense": dense, "pooled": pooled}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["dense"]

    def train(self, mode: bool = True) -> "DinoDenseEncoder":
        super().train(mode)
        self.backbone.eval()
        return self


class MarsCVFPHead(nn.Module):
    """DINO/iBOT-style projection head used by MarsCVFP."""

    def __init__(self, in_dim: int, out_dim: int = 4096, hidden_dim: int = 2048, bottleneck_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_mcvn_from_checkpoint_args(args: dict[str, Any]) -> MCVN:
    return MCVN(
        model=str(args.get("model", "mcvn_b")),
        image_size=int(args.get("image_size", 400)),
        pretrained_vit=False,
    )
