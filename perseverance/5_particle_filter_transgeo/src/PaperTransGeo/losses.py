from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftTripletBiLoss(nn.Module):
    """Official TransGeo-style bidirectional soft triplet loss on cosine scores."""

    def __init__(self, alpha: float = 20.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        query_embeddings: torch.Tensor,
        reference_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        loss_1, mean_pos_1, mean_neg_1 = self.single_forward(
            query_embeddings,
            reference_embeddings,
        )
        loss_2, mean_pos_2, mean_neg_2 = self.single_forward(
            reference_embeddings,
            query_embeddings,
        )
        loss = 0.5 * (loss_1 + loss_2)
        mean_pos = 0.5 * (mean_pos_1 + mean_pos_2)
        mean_neg = 0.5 * (mean_neg_1 + mean_neg_2)
        return loss, mean_pos, mean_neg

    def single_forward(
        self,
        query_embeddings: torch.Tensor,
        reference_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
        reference_embeddings = F.normalize(reference_embeddings, p=2, dim=1)
        similarity = query_embeddings @ reference_embeddings.T
        batch_size = similarity.size(0)

        positive_mask = torch.eye(
            batch_size,
            dtype=torch.bool,
            device=similarity.device,
        )
        negative_mask = ~positive_mask
        positive_similarity = similarity[positive_mask]
        negative_similarity = similarity[negative_mask].reshape(batch_size, batch_size - 1)

        expanded_positive = positive_similarity.unsqueeze(1).expand_as(
            negative_similarity
        )
        loss_batch = F.softplus(
            (negative_similarity - expanded_positive) * self.alpha
        )
        if torch.isnan(loss_batch).any():
            raise FloatingPointError("NaN detected in SoftTripletBiLoss.")

        return (
            loss_batch.mean(),
            positive_similarity.mean().item(),
            negative_similarity.mean().item(),
        )


def cosine_similarity_matrix(
    query_embeddings: torch.Tensor,
    reference_embeddings: torch.Tensor,
) -> torch.Tensor:
    query_embeddings = F.normalize(query_embeddings, p=2, dim=1)
    reference_embeddings = F.normalize(reference_embeddings, p=2, dim=1)
    return query_embeddings @ reference_embeddings.T


def batch_all_soft_margin_triplet_from_distances(
    distances: torch.Tensor,
    alpha: float = 20.0,
) -> torch.Tensor:
    losses = []
    batch_size = distances.size(0)
    for anchor_index in range(batch_size):
        positive = distances[anchor_index, anchor_index]
        negative_mask = torch.ones(batch_size, dtype=torch.bool, device=distances.device)
        negative_mask[anchor_index] = False
        negatives = distances[anchor_index, negative_mask]
        losses.append(F.softplus(alpha * (positive - negatives)).mean())
    return torch.stack(losses).mean()


def symmetric_batch_all_triplet_loss(
    distances: torch.Tensor,
    alpha: float = 20.0,
) -> torch.Tensor:
    ground_to_aerial = batch_all_soft_margin_triplet_from_distances(
        distances,
        alpha=alpha,
    )
    aerial_to_ground = batch_all_soft_margin_triplet_from_distances(
        distances.T,
        alpha=alpha,
    )
    return 0.5 * (ground_to_aerial + aerial_to_ground)


def retrieval_metrics_from_scores(
    scores: torch.Tensor,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    ranks = ranks_from_scores(scores)
    metrics = {}
    ranks_tensor = torch.tensor(ranks, device=scores.device)
    for k in ks:
        effective_k = min(k, scores.size(1))
        metrics[f"top{k}"] = (ranks_tensor <= effective_k).float().mean().item()
    metrics["mean_rank"] = ranks_tensor.float().mean().item()
    metrics["mrr"] = (1.0 / ranks_tensor.float()).mean().item()
    metrics["top1pct"] = (
        ranks_tensor <= max(1, math.ceil(scores.size(1) * 0.01))
    ).float().mean().item()
    metrics["top20pct"] = (
        ranks_tensor <= max(1, math.ceil(scores.size(1) * 0.20))
    ).float().mean().item()
    return metrics


def retrieval_metrics_from_distances(
    distances: torch.Tensor,
    ks: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    return retrieval_metrics_from_scores(-distances, ks=ks)


def ranks_from_scores(scores: torch.Tensor) -> list[int]:
    sorted_indices = torch.argsort(scores, dim=1, descending=True)
    ranks = []
    for row_index in range(scores.size(0)):
        positive_positions = torch.nonzero(
            sorted_indices[row_index] == row_index,
            as_tuple=False,
        )
        ranks.append(int(positive_positions[0].item()) + 1)
    return ranks


def mean_similarity_separation_from_scores(scores: torch.Tensor) -> float:
    positives = torch.diagonal(scores)
    negative_mask = ~torch.eye(
        scores.size(0),
        dtype=torch.bool,
        device=scores.device,
    )
    negatives = scores[negative_mask].reshape(scores.size(0), -1)
    return (positives - negatives.mean(dim=1)).mean().item()


def mean_similarity_separation(distances: torch.Tensor) -> float:
    return mean_similarity_separation_from_scores(-distances)
