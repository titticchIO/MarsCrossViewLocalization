from __future__ import annotations

import torch
import torch.nn.functional as F


def downsample_mask(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if mask.dim() == 3:
        mask = mask[:, None]
    return (F.interpolate(mask.float(), size=size, mode="nearest") > 0.5).float()


def census_transform_2d(image: torch.Tensor) -> torch.Tensor:
    """Return 8-bit census descriptors from a [B,1,H,W] tensor."""
    if image.dim() != 4 or image.shape[1] != 1:
        raise ValueError("census_transform_2d expects [B,1,H,W]")
    padded = F.pad(image, (1, 1, 1, 1), mode="replicate")
    center = padded[:, :, 1:-1, 1:-1]
    bits = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neigh = padded[:, :, 1 + dy : 1 + dy + image.shape[2], 1 + dx : 1 + dx + image.shape[3]]
            bits.append((center > neigh).float())
    return torch.cat(bits, dim=1)


def feature_census_score(rover: torch.Tensor, candidate: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Higher is better. Uses census on the channel-mean feature map plus dense cosine."""
    rover = F.normalize(rover, p=2, dim=1)
    candidate = F.normalize(candidate, p=2, dim=1)
    cosine = (rover * candidate).sum(dim=1, keepdim=True)
    rover_gray = rover.mean(dim=1, keepdim=True)
    cand_gray = candidate.mean(dim=1, keepdim=True)
    rover_census = census_transform_2d(rover_gray)
    cand_census = census_transform_2d(cand_gray)
    hamming_similarity = 1.0 - (rover_census != cand_census).float().mean(dim=1, keepdim=True)
    score_map = 0.5 * cosine + 0.5 * hamming_similarity
    if mask is not None:
        mask = downsample_mask(mask, score_map.shape[-2:])
        denom = mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
        return (score_map * mask).sum(dim=(1, 2, 3)) / denom
    return score_map.mean(dim=(1, 2, 3))


def pyramid_feature_census_score(
    rover: torch.Tensor,
    candidate: torch.Tensor,
    mask: torch.Tensor | None = None,
    levels: tuple[int, ...] = (1, 2, 4, 8),
) -> torch.Tensor:
    scores = []
    weights = torch.tensor([1.0 / level for level in levels], device=rover.device)
    weights = weights / weights.sum()
    for level, weight in zip(levels, weights):
        if level == 1:
            r, c = rover, candidate
            m = mask
        else:
            r = F.avg_pool2d(rover, kernel_size=level, stride=level, ceil_mode=True)
            c = F.avg_pool2d(candidate, kernel_size=level, stride=level, ceil_mode=True)
            m = None if mask is None else F.avg_pool2d(mask.float(), kernel_size=level, stride=level, ceil_mode=True) > 0.25
        scores.append(weight * feature_census_score(r, c, m))
    return torch.stack(scores, dim=0).sum(dim=0)
