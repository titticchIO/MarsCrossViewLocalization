from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, ViT_B_16_Weights, resnet18, vit_b_16
from torchvision.models.vision_transformer import interpolate_embeddings

from PaperTransGeo.losses import cosine_similarity_matrix


DEIT_SMALL_DISTILLED_URL = (
    "https://dl.fbaipublicfiles.com/deit/"
    "deit_small_distilled_patch16_224-649709d9.pth"
)

PAPER_TRANS_GEO_BACKBONES = {
    "custom",
    "vit_b_16",
    "transgeo_deit_small_distilled",
    "resnet18",
}


def is_paper_transgeo_checkpoint(checkpoint: dict[str, Any]) -> bool:
    """Return True for checkpoints produced by the PaperTransGeo trainers."""
    checkpoint_args = checkpoint.get("args", {})
    backbone = str(checkpoint_args.get("backbone", ""))
    if backbone not in PAPER_TRANS_GEO_BACKBONES:
        return False

    if backbone != "resnet18":
        return True

    state_dict = checkpoint.get("model_state_dict", {})
    return any(
        key.startswith("ground_encoder.backbone.")
        for key in state_dict
    )


class PatchTransformerEncoder(nn.Module):
    """Compact ViT-style fallback kept for existing checkpoints/debug runs."""

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 16,
        in_channels: int = 3,
        transformer_dim: int = 384,
        num_layers: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        embedding_dim: int = 32,
        dropout: float = 0.1,
        pooling: str = "cls",
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        if transformer_dim % num_heads != 0:
            raise ValueError("transformer_dim must be divisible by num_heads")
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be either 'cls' or 'mean'")

        self.pooling = pooling
        num_patches_per_side = image_size // patch_size
        self.patch_embed = nn.Conv2d(
            in_channels,
            transformer_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, transformer_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches_per_side * num_patches_per_side + 1, transformer_dim)
        )
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=int(transformer_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(transformer_dim)
        self.projector = nn.Linear(transformer_dim, embedding_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.projector.weight, std=0.02)
        nn.init.zeros_(self.projector.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = self.dropout(x + self.pos_embed)
        x = self.transformer(x)
        x = x[:, 1:].mean(dim=1) if self.pooling == "mean" else x[:, 0]
        x = self.projector(self.norm(x))
        return F.normalize(x, p=2, dim=1)


class TorchvisionViTEncoder(nn.Module):
    """ViT-B/16 baseline retained for ablations; not the paper-faithful backbone."""

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 16,
        embedding_dim: int = 32,
        dropout: float = 0.0,
        pooling: str = "cls",
        pretrained_imagenet: bool = False,
    ) -> None:
        super().__init__()
        if patch_size != 16:
            raise ValueError("torchvision ViT-B/16 requires --patch-size 16")
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be either 'cls' or 'mean'")

        self.pooling = pooling
        self.backbone = vit_b_16(weights=None, image_size=image_size, dropout=dropout)
        if pretrained_imagenet:
            state_dict = ViT_B_16_Weights.IMAGENET1K_V1.get_state_dict(progress=True)
            if image_size != 224:
                state_dict = interpolate_embeddings(
                    image_size=image_size,
                    patch_size=patch_size,
                    model_state=state_dict,
                    reset_heads=True,
                )
            self.backbone.load_state_dict(state_dict, strict=False)
        self.projector = nn.Linear(self.backbone.hidden_dim, embedding_dim)
        nn.init.trunc_normal_(self.projector.weight, std=0.02)
        nn.init.zeros_(self.projector.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = self.backbone._process_input(x)
        cls_token = self.backbone.class_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.backbone.encoder(x)
        x = x[:, 1:].mean(dim=1) if self.pooling == "mean" else x[:, 0]
        x = self.projector(x)
        return F.normalize(x, p=2, dim=1)


class TorchvisionResNet18Encoder(nn.Module):
    """ResNet18 retrieval baseline with a learned projection head."""

    def __init__(
        self,
        embedding_dim: int = 32,
        dropout: float = 0.0,
        pretrained_imagenet: bool = False,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_imagenet else None
        self.backbone = resnet18(weights=weights)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.projector = nn.Linear(feature_dim, embedding_dim)
        nn.init.trunc_normal_(self.projector.weight, std=0.02)
        nn.init.zeros_(self.projector.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.projector(self.dropout(x))
        return F.normalize(x, p=2, dim=1)


class TransGeoDeiTDistilledEncoder(nn.Module):
    """TransGeo stage-1 encoder: DeiT-small distilled patch16 with 32-D head."""

    def __init__(
        self,
        image_size: int = 256,
        embedding_dim: int = 32,
        pretrained_transgeo: bool = True,
        crop: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.embedding_dim = embedding_dim
        self.crop = crop
        self.backbone = self._create_deit_model(
            image_size=image_size,
            embedding_dim=embedding_dim,
        )
        if pretrained_transgeo:
            self._load_transgeo_deit_initialisation()

    @staticmethod
    def _create_deit_model(image_size: int, embedding_dim: int) -> nn.Module:
        try:
            import timm
        except ImportError as exc:
            raise ImportError(
                "The paper-faithful TransGeo backbone requires timm. "
                "Install it with: .\\.conda\\python.exe -m pip install timm"
            ) from exc
        return timm.create_model(
            "deit_small_distilled_patch16_224",
            pretrained=False,
            img_size=(image_size, image_size),
            num_classes=embedding_dim,
        )

    def _load_transgeo_deit_initialisation(self) -> None:
        checkpoint = torch.hub.load_state_dict_from_url(
            DEIT_SMALL_DISTILLED_URL,
            map_location="cpu",
            check_hash=True,
        )
        state_dict = checkpoint["model"]
        state_dict = dict(state_dict)
        state_dict["pos_embed"] = _resize_distilled_pos_embed(
            state_dict["pos_embed"],
            self.backbone.pos_embed.shape,
        )
        _replace_distilled_heads(
            state_dict=state_dict,
            embedding_dim=self.embedding_dim,
        )
        self.backbone.load_state_dict(state_dict, strict=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.backbone(x)
        if isinstance(output, (tuple, list)):
            output = 0.5 * (output[0] + output[1])
        return F.normalize(output, p=2, dim=1)


class TransGeoDualEncoder(nn.Module):
    """Separate ground and aerial encoders, matching TransGeo-style retrieval.

    Supports multi-patch ground input: when ground has shape [B, P, C, H, W],
    each patch is encoded independently and embeddings are aggregated via mean
    pooling before L2-normalisation.
    """

    def __init__(
        self,
        backbone: str = "transgeo_deit_small_distilled",
        image_size: int = 256,
        patch_size: int = 16,
        in_channels: int = 3,
        transformer_dim: int = 384,
        num_layers: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        embedding_dim: int = 32,
        dropout: float = 0.0,
        pooling: str = "cls",
        pretrained_imagenet: bool = False,
        pretrained_transgeo: bool = True,
    ) -> None:
        super().__init__()
        if backbone == "custom":
            encoder_kwargs: dict[str, Any] = {
                "image_size": image_size,
                "patch_size": patch_size,
                "in_channels": in_channels,
                "transformer_dim": transformer_dim,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "mlp_ratio": mlp_ratio,
                "embedding_dim": embedding_dim,
                "dropout": dropout,
                "pooling": pooling,
            }
            self.ground_encoder = PatchTransformerEncoder(**encoder_kwargs)
            self.aerial_encoder = PatchTransformerEncoder(**encoder_kwargs)
        elif backbone == "vit_b_16":
            encoder_kwargs = {
                "image_size": image_size,
                "patch_size": patch_size,
                "embedding_dim": embedding_dim,
                "dropout": dropout,
                "pooling": pooling,
                "pretrained_imagenet": pretrained_imagenet,
            }
            self.ground_encoder = TorchvisionViTEncoder(**encoder_kwargs)
            self.aerial_encoder = TorchvisionViTEncoder(**encoder_kwargs)
        elif backbone == "transgeo_deit_small_distilled":
            encoder_kwargs = {
                "image_size": image_size,
                "embedding_dim": embedding_dim,
                "pretrained_transgeo": pretrained_transgeo,
            }
            self.ground_encoder = TransGeoDeiTDistilledEncoder(
                **encoder_kwargs,
                crop=False,
            )
            self.aerial_encoder = TransGeoDeiTDistilledEncoder(
                **encoder_kwargs,
                crop=False,
            )
        elif backbone == "resnet18":
            encoder_kwargs = {
                "embedding_dim": embedding_dim,
                "dropout": dropout,
                "pretrained_imagenet": pretrained_imagenet,
            }
            self.ground_encoder = TorchvisionResNet18Encoder(**encoder_kwargs)
            self.aerial_encoder = TorchvisionResNet18Encoder(**encoder_kwargs)
        else:
            raise ValueError(
                "backbone must be one of: custom, vit_b_16, "
                "transgeo_deit_small_distilled, resnet18"
            )

    def forward_ground(self, ground: torch.Tensor) -> torch.Tensor:
        """Encode ground images. Handles both [B,C,H,W] and [B,P,C,H,W]."""
        if ground.dim() == 4:
            return self.ground_encoder(ground)
        if ground.dim() == 5:
            return self._forward_ground_multipatch(ground)
        raise ValueError(
            "ground must have shape [B, C, H, W] or [B, P, C, H, W]."
        )

    def _forward_ground_multipatch(self, ground: torch.Tensor) -> torch.Tensor:
        """Encode multi-patch ground: [B, P, C, H, W] -> [B, D]."""
        batch_size, num_patches, channels, height, width = ground.shape
        flat = ground.reshape(batch_size * num_patches, channels, height, width)
        patch_embeddings = self.ground_encoder(flat)
        patch_embeddings = patch_embeddings.reshape(batch_size, num_patches, -1)
        # Aggregate via mean and re-normalise
        aggregated = patch_embeddings.mean(dim=1)
        return F.normalize(aggregated, p=2, dim=1)

    def forward_ground_patches(self, ground: torch.Tensor) -> torch.Tensor:
        """Return per-patch embeddings [B, P, D] (useful for max-similarity)."""
        if ground.dim() == 4:
            return self.ground_encoder(ground).unsqueeze(1)
        if ground.dim() != 5:
            raise ValueError(
                "ground must have shape [B, C, H, W] or [B, P, C, H, W]."
            )
        batch_size, num_patches, channels, height, width = ground.shape
        flat = ground.reshape(batch_size * num_patches, channels, height, width)
        patch_embeddings = self.ground_encoder(flat)
        return patch_embeddings.reshape(batch_size, num_patches, -1)

    def forward_aerial(self, aerial: torch.Tensor) -> torch.Tensor:
        return self.aerial_encoder(aerial)

    def forward(self, ground: torch.Tensor, aerial: torch.Tensor) -> dict[str, torch.Tensor]:
        ground_embedding = self.forward_ground(ground)
        aerial_embedding = self.forward_aerial(aerial)
        similarity = cosine_similarity_matrix(ground_embedding, aerial_embedding)
        distances = torch.cdist(ground_embedding, aerial_embedding, p=2).pow(2)
        return {
            "ground_embedding": ground_embedding,
            "aerial_embedding": aerial_embedding,
            "similarity_matrix": similarity,
            "distance_matrix": distances,
        }


def _resize_distilled_pos_embed(
    pos_embed: torch.Tensor,
    target_shape: torch.Size,
) -> torch.Tensor:
    if tuple(pos_embed.shape) == tuple(target_shape):
        return pos_embed
    target_num_tokens = target_shape[1]
    target_grid_tokens = target_num_tokens - 2
    target_grid = int(math.sqrt(target_grid_tokens))
    if target_grid * target_grid != target_grid_tokens:
        raise ValueError("Target DeiT positional embedding is not square.")

    token_embed = pos_embed[:, :2, :]
    patch_embed = pos_embed[:, 2:, :]
    source_grid = int(math.sqrt(patch_embed.shape[1]))
    if source_grid * source_grid != patch_embed.shape[1]:
        raise ValueError("Source DeiT positional embedding is not square.")
    patch_embed = patch_embed.reshape(1, source_grid, source_grid, -1).permute(0, 3, 1, 2)
    patch_embed = F.interpolate(
        patch_embed,
        size=(target_grid, target_grid),
        mode="bilinear",
        align_corners=False,
    )
    patch_embed = patch_embed.permute(0, 2, 3, 1).reshape(1, target_grid_tokens, -1)
    return torch.cat([token_embed, patch_embed], dim=1)


def _replace_distilled_heads(
    state_dict: dict[str, torch.Tensor],
    embedding_dim: int,
) -> None:
    if embedding_dim == 1000:
        return
    state_dict["head.weight"] = _repeat_head_tensor(
        state_dict["head.weight"],
        embedding_dim,
    )
    state_dict["head.bias"] = _repeat_head_tensor(
        state_dict["head.bias"],
        embedding_dim,
    )
    # Match the original TransGeo loader: the distilled head is initialised from
    # the resized standard head after it has been adapted to the target dim.
    state_dict["head_dist.weight"] = state_dict["head.weight"].clone()
    state_dict["head_dist.bias"] = state_dict["head.bias"].clone()


def _repeat_head_tensor(tensor: torch.Tensor, output_dim: int) -> torch.Tensor:
    repeat_shape = [1] * tensor.dim()
    repeat_shape[0] = math.ceil(output_dim / tensor.shape[0])
    return tensor.repeat(*repeat_shape)[:output_dim].clone()
