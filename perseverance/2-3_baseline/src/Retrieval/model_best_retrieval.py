import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, ResNet18_Weights
from torchvision.models import mobilenet_v2, resnet18


SUPPORTED_BACKBONES = {"mobilenet_v2", "resnet18"}


class MobileNetV2Encoder(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        pretrained=True,
        dropout=0.3,
        trainable_backbone_layers=4,
    ):
        super().__init__()

        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights)

        self.features = backbone.features
        self.trainable_backbone_layers = trainable_backbone_layers
        if self.trainable_backbone_layers < 0:
            raise ValueError("trainable_backbone_layers must be >= 0.")
        if self.trainable_backbone_layers > len(self.features):
            raise ValueError(
                f"trainable_backbone_layers must be <= {len(self.features)} "
                "for MobileNetV2."
            )

        self._frozen_feature_blocks = list(self.features)
        for param in self.features.parameters():
            param.requires_grad = False

        if self.trainable_backbone_layers > 0:
            trainable_blocks = list(self.features)[-self.trainable_backbone_layers :]
            self._frozen_feature_blocks = list(self.features)[
                : -self.trainable_backbone_layers
            ]
            for block in trainable_blocks:
                for param in block.parameters():
                    param.requires_grad = True

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projector = nn.Sequential(
            nn.Linear(1280, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for block in self._frozen_feature_blocks:
                block.eval()
        return self

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.projector(x)
        return F.normalize(x, p=2, dim=1)


class ResNet18Encoder(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        pretrained=True,
        dropout=0.3,
        trainable_backbone_layers=1,
    ):
        super().__init__()

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.features = nn.Sequential(
            stem,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        self.trainable_backbone_layers = trainable_backbone_layers
        if self.trainable_backbone_layers < 0:
            raise ValueError("trainable_backbone_layers must be >= 0.")
        if self.trainable_backbone_layers > len(self.features):
            raise ValueError(
                f"trainable_backbone_layers must be <= {len(self.features)} "
                "for ResNet18."
            )

        self._frozen_feature_blocks = list(self.features)
        for param in self.features.parameters():
            param.requires_grad = False

        if self.trainable_backbone_layers > 0:
            trainable_blocks = list(self.features)[-self.trainable_backbone_layers :]
            self._frozen_feature_blocks = list(self.features)[
                : -self.trainable_backbone_layers
            ]
            for block in trainable_blocks:
                for param in block.parameters():
                    param.requires_grad = True

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projector = nn.Sequential(
            nn.Linear(512, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for block in self._frozen_feature_blocks:
                block.eval()
        return self

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.projector(x)
        return F.normalize(x, p=2, dim=1)


def build_encoder(
    backbone,
    embedding_dim=256,
    pretrained=True,
    dropout=0.3,
    trainable_backbone_layers=4,
):
    if backbone == "mobilenet_v2":
        return MobileNetV2Encoder(
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
            trainable_backbone_layers=trainable_backbone_layers,
        )
    if backbone == "resnet18":
        return ResNet18Encoder(
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
            trainable_backbone_layers=trainable_backbone_layers,
        )
    raise ValueError(
        f"Unsupported backbone '{backbone}'. "
        f"Supported backbones: {sorted(SUPPORTED_BACKBONES)}."
    )


class CrossViewSiameseNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        pretrained=True,
        dropout=0.3,
        trainable_backbone_layers=4,
        patch_aggregation="mean",
        backbone="mobilenet_v2",
    ):
        super().__init__()

        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. "
                f"Supported backbones: {sorted(SUPPORTED_BACKBONES)}."
            )
        if patch_aggregation not in {"mean", "max_similarity"}:
            raise ValueError("patch_aggregation must be 'mean' or 'max_similarity'.")

        self.backbone = backbone
        self.patch_aggregation = patch_aggregation
        self.encoder = build_encoder(
            backbone=backbone,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
            trainable_backbone_layers=trainable_backbone_layers,
        )

    def forward_once(self, x):
        return self.encoder(x)

    def forward_ground_patches(self, ground):
        if ground.dim() == 4:
            return self.forward_once(ground).unsqueeze(1)
        if ground.dim() != 5:
            raise ValueError(
                "ground must have shape [B, C, H, W] or [B, P, C, H, W]."
            )

        batch_size, num_patches, channels, height, width = ground.shape
        flat_ground = ground.reshape(batch_size * num_patches, channels, height, width)
        patch_embeddings = self.forward_once(flat_ground)
        return patch_embeddings.reshape(batch_size, num_patches, -1)

    def forward_ground(self, ground):
        if ground.dim() == 4:
            return self.forward_once(ground)
        patch_embeddings = self.forward_ground_patches(ground)
        ground_embedding = patch_embeddings.mean(dim=1)
        return F.normalize(ground_embedding, p=2, dim=1)

    def patch_to_overhead_distance(self, patch_embeddings, overhead_embedding):
        expanded_overhead = overhead_embedding.unsqueeze(1).expand_as(patch_embeddings)
        patch_distances = F.pairwise_distance(
            patch_embeddings,
            expanded_overhead,
            p=2,
        )
        return patch_distances.min(dim=1).values

    def forward(self, ground, overhead):
        overhead_embedding = self.forward_once(overhead)

        patch_embeddings = None
        if ground.dim() == 5 and self.patch_aggregation == "max_similarity":
            patch_embeddings = self.forward_ground_patches(ground)
            ground_embedding = F.normalize(patch_embeddings.mean(dim=1), p=2, dim=1)
            distance = self.patch_to_overhead_distance(
                patch_embeddings,
                overhead_embedding,
            )
        else:
            ground_embedding = self.forward_ground(ground)
            distance = F.pairwise_distance(ground_embedding, overhead_embedding, p=2)

        output = {
            "ground_embedding": ground_embedding,
            "overhead_embedding": overhead_embedding,
            "distance": distance,
        }
        if patch_embeddings is not None:
            output["patch_embeddings"] = patch_embeddings
        return output


class CrossViewDualEncoderNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        pretrained=True,
        dropout=0.3,
        trainable_backbone_layers=4,
        patch_aggregation="mean",
        backbone="mobilenet_v2",
    ):
        super().__init__()

        if backbone not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. "
                f"Supported backbones: {sorted(SUPPORTED_BACKBONES)}."
            )
        if patch_aggregation not in {"mean", "max_similarity"}:
            raise ValueError("patch_aggregation must be 'mean' or 'max_similarity'.")

        self.backbone = backbone
        self.patch_aggregation = patch_aggregation
        self.ground_encoder = build_encoder(
            backbone=backbone,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
            trainable_backbone_layers=trainable_backbone_layers,
        )
        self.overhead_encoder = build_encoder(
            backbone=backbone,
            embedding_dim=embedding_dim,
            pretrained=pretrained,
            dropout=dropout,
            trainable_backbone_layers=trainable_backbone_layers,
        )

    def forward_once(self, x):
        return self.overhead_encoder(x)

    def forward_ground_patches(self, ground):
        if ground.dim() == 4:
            return self.ground_encoder(ground).unsqueeze(1)
        if ground.dim() != 5:
            raise ValueError(
                "ground must have shape [B, C, H, W] or [B, P, C, H, W]."
            )

        batch_size, num_patches, channels, height, width = ground.shape
        flat_ground = ground.reshape(batch_size * num_patches, channels, height, width)
        patch_embeddings = self.ground_encoder(flat_ground)
        return patch_embeddings.reshape(batch_size, num_patches, -1)

    def forward_ground(self, ground):
        if ground.dim() == 4:
            return self.ground_encoder(ground)
        patch_embeddings = self.forward_ground_patches(ground)
        ground_embedding = patch_embeddings.mean(dim=1)
        return F.normalize(ground_embedding, p=2, dim=1)

    def patch_to_overhead_distance(self, patch_embeddings, overhead_embedding):
        expanded_overhead = overhead_embedding.unsqueeze(1).expand_as(patch_embeddings)
        patch_distances = F.pairwise_distance(
            patch_embeddings,
            expanded_overhead,
            p=2,
        )
        return patch_distances.min(dim=1).values

    def forward(self, ground, overhead):
        overhead_embedding = self.overhead_encoder(overhead)

        patch_embeddings = None
        if ground.dim() == 5 and self.patch_aggregation == "max_similarity":
            patch_embeddings = self.forward_ground_patches(ground)
            ground_embedding = F.normalize(patch_embeddings.mean(dim=1), p=2, dim=1)
            distance = self.patch_to_overhead_distance(
                patch_embeddings,
                overhead_embedding,
            )
        else:
            ground_embedding = self.forward_ground(ground)
            distance = F.pairwise_distance(ground_embedding, overhead_embedding, p=2)

        output = {
            "ground_embedding": ground_embedding,
            "overhead_embedding": overhead_embedding,
            "distance": distance,
        }
        if patch_embeddings is not None:
            output["patch_embeddings"] = patch_embeddings
        return output
