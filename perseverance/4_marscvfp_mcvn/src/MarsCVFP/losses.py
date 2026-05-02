from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def masked_dense_cosine(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    sim = (F.normalize(a, p=2, dim=1) * F.normalize(b, p=2, dim=1)).sum(dim=1)
    if mask is None:
        return sim.mean(dim=(1, 2))
    if mask.dim() == 4:
        mask = mask[:, 0]
    mask = F.interpolate(mask[:, None].float(), size=sim.shape[-2:], mode="nearest")[:, 0]
    denom = mask.sum(dim=(1, 2)).clamp_min(1.0)
    return (sim * mask).sum(dim=(1, 2)) / denom


def koleo_loss(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.shape[0] < 2:
        return x.new_tensor(0.0)
    x = F.normalize(x, p=2, dim=1)
    distances = torch.cdist(x, x, p=2)
    distances = distances + torch.eye(x.shape[0], device=x.device, dtype=torch.bool) * 1e6
    nearest = distances.min(dim=1).values.clamp_min(eps)
    return -torch.log(nearest).mean()


def dino_cross_entropy(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
    center: torch.Tensor | None = None,
) -> torch.Tensor:
    if center is not None:
        teacher_logits = teacher_logits - center
    teacher_prob = F.softmax(teacher_logits.detach() / teacher_temp, dim=-1)
    student_log_prob = F.log_softmax(student_logits / student_temp, dim=-1)
    return -(teacher_prob * student_log_prob).sum(dim=-1).mean()


def multi_crop_dino_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
    center: torch.Tensor | None = None,
) -> torch.Tensor:
    """DINO-style cross-entropy from all student crops to all teacher global crops."""
    if student_logits.dim() != 3 or teacher_logits.dim() != 3:
        raise ValueError("student_logits and teacher_logits must be [B, num_crops, D].")
    losses: list[torch.Tensor] = []
    for teacher_idx in range(teacher_logits.shape[1]):
        for student_idx in range(student_logits.shape[1]):
            losses.append(
                dino_cross_entropy(
                    student_logits[:, student_idx],
                    teacher_logits[:, teacher_idx],
                    student_temp=student_temp,
                    teacher_temp=teacher_temp,
                    center=center,
                )
            )
    if not losses:
        return student_logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def ibot_patch_cross_entropy(
    student_patch_logits: torch.Tensor,
    teacher_patch_logits: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
    center: torch.Tensor | None = None,
) -> torch.Tensor:
    """iBOT-style patch-token distillation on selected masked patches."""
    if student_patch_logits.numel() == 0:
        return student_patch_logits.new_tensor(0.0)
    return dino_cross_entropy(
        student_patch_logits,
        teacher_patch_logits,
        student_temp=student_temp,
        teacher_temp=teacher_temp,
        center=center,
    )


def coarse_to_fine_contrastive_loss(
    rover_dense: torch.Tensor,
    positive_dense: torch.Tensor,
    negative_dense: torch.Tensor,
    teacher_rover_dense: torch.Tensor | None = None,
    teacher_positive_dense: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    strides: tuple[int, ...] = (16, 8, 4, 2, 1),
    temperature: float = 0.1,
    kl_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-resolution contrastive loss over dense feature maps.

    negative_dense accepts [B, K, C, H, W]. The positive class is always index 0.
    """
    if negative_dense.dim() != 5:
        raise ValueError("negative_dense must have shape [B, K, C, H, W].")
    losses: list[torch.Tensor] = []
    pos_values: list[torch.Tensor] = []
    neg_values: list[torch.Tensor] = []
    weights = torch.tensor([1.0 / stride for stride in strides], device=rover_dense.device)
    weights = weights / weights.sum()
    batch, neg_count = negative_dense.shape[:2]
    for stride, weight in zip(strides, weights):
        teacher_rover = teacher_pos = None
        if stride > 1:
            kernel = stride
            rover = F.avg_pool2d(rover_dense, kernel_size=kernel, stride=kernel, ceil_mode=True)
            pos = F.avg_pool2d(positive_dense, kernel_size=kernel, stride=kernel, ceil_mode=True)
            neg = F.avg_pool2d(
                negative_dense.reshape(batch * neg_count, *negative_dense.shape[2:]),
                kernel_size=kernel,
                stride=kernel,
                ceil_mode=True,
            ).reshape(batch, neg_count, *rover.shape[1:])
            scale_mask = None
            if mask is not None:
                scale_mask = F.avg_pool2d(mask.float(), kernel_size=kernel, stride=kernel, ceil_mode=True) > 0.25
            if teacher_rover_dense is not None and teacher_positive_dense is not None:
                teacher_rover = F.avg_pool2d(teacher_rover_dense, kernel_size=kernel, stride=kernel, ceil_mode=True)
                teacher_pos = F.avg_pool2d(teacher_positive_dense, kernel_size=kernel, stride=kernel, ceil_mode=True)
        else:
            rover, pos, neg = rover_dense, positive_dense, negative_dense
            scale_mask = mask
            teacher_rover = teacher_rover_dense
            teacher_pos = teacher_positive_dense
        pos_score = masked_dense_cosine(rover, pos, scale_mask)
        neg_scores = []
        for idx in range(neg_count):
            neg_scores.append(masked_dense_cosine(rover, neg[:, idx], scale_mask))
        neg_score = torch.stack(neg_scores, dim=1)
        logits = torch.cat([pos_score[:, None], neg_score], dim=1) / temperature
        target = torch.zeros(batch, dtype=torch.long, device=rover_dense.device)
        scale_loss = F.cross_entropy(logits, target)
        if teacher_rover is not None and teacher_pos is not None and kl_weight > 0:
            student_map = (F.normalize(rover, p=2, dim=1) * F.normalize(pos, p=2, dim=1)).sum(dim=1)
            teacher_map = (F.normalize(teacher_rover.detach(), p=2, dim=1) * F.normalize(teacher_pos.detach(), p=2, dim=1)).sum(dim=1)
            if scale_mask is not None:
                local_mask = scale_mask[:, 0] if scale_mask.dim() == 4 else scale_mask
                if local_mask.shape[-2:] != student_map.shape[-2:]:
                    local_mask = F.interpolate(
                        local_mask[:, None].float(),
                        size=student_map.shape[-2:],
                        mode="nearest",
                    )[:, 0]
                student_map = student_map.masked_fill(~local_mask.bool(), -1e4)
                teacher_map = teacher_map.masked_fill(~local_mask.bool(), -1e4)
            student_log_prob = F.log_softmax(student_map.flatten(1) / temperature, dim=1)
            teacher_prob = F.softmax(teacher_map.flatten(1) / temperature, dim=1)
            scale_loss = scale_loss + kl_weight * F.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
        losses.append(weight * scale_loss)
        pos_values.append(pos_score.detach())
        neg_values.append(neg_score.mean(dim=1).detach())
    loss = torch.stack(losses).sum()
    return loss, torch.cat(pos_values).mean(), torch.cat(neg_values).mean()


class MarsCVFPLoss(nn.Module):
    """Practical MarsCVFP objective: raw self-distillation + coarse-to-fine contrast."""

    def __init__(
        self,
        cf_weight: float = 0.5,
        cf_temperature: float = 0.1,
        student_temp: float = 0.1,
        teacher_temp: float = 0.04,
        out_dim: int = 4096,
        center_momentum: float = 0.9,
        ibot_weight: float = 1.0,
        koleo_weight: float = 0.1,
        cf_kl_weight: float = 1.0,
        cross_view_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.cf_weight = cf_weight
        self.cf_temperature = cf_temperature
        self.student_temp = student_temp
        self.teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        self.ibot_weight = ibot_weight
        self.koleo_weight = koleo_weight
        self.cf_kl_weight = cf_kl_weight
        self.cross_view_weight = cross_view_weight
        self.register_buffer("center", torch.zeros(1, out_dim))

    @torch.no_grad()
    def update_center(self, teacher_logits: torch.Tensor) -> None:
        batch_center = teacher_logits.mean(dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center * (1.0 - self.center_momentum))

    def forward(
        self,
        student_rover: dict[str, torch.Tensor],
        student_positive: dict[str, torch.Tensor],
        student_negatives_dense: torch.Tensor,
        teacher_rover_logits: torch.Tensor,
        teacher_positive_logits: torch.Tensor,
        student_rover_logits: torch.Tensor,
        student_positive_logits: torch.Tensor,
        mask: torch.Tensor | None = None,
        student_crop_logits: torch.Tensor | None = None,
        teacher_crop_logits: torch.Tensor | None = None,
        student_patch_logits: torch.Tensor | None = None,
        teacher_patch_logits: torch.Tensor | None = None,
        teacher_rover_dense: torch.Tensor | None = None,
        teacher_positive_dense: torch.Tensor | None = None,
        update_center: bool = True,
    ) -> dict[str, torch.Tensor]:
        raw_rover = dino_cross_entropy(
            student_rover_logits,
            teacher_rover_logits,
            self.student_temp,
            self.teacher_temp,
            self.center,
        )
        raw_positive = dino_cross_entropy(
            student_positive_logits,
            teacher_positive_logits,
            self.student_temp,
            self.teacher_temp,
            self.center,
        )
        cross_rover_positive = dino_cross_entropy(
            student_rover_logits,
            teacher_positive_logits,
            self.student_temp,
            self.teacher_temp,
            self.center,
        )
        cross_positive_rover = dino_cross_entropy(
            student_positive_logits,
            teacher_rover_logits,
            self.student_temp,
            self.teacher_temp,
            self.center,
        )
        cross_view = 0.5 * (cross_rover_positive + cross_positive_rover)
        if student_crop_logits is not None and teacher_crop_logits is not None:
            multicrop = multi_crop_dino_loss(
                student_crop_logits,
                teacher_crop_logits,
                self.student_temp,
                self.teacher_temp,
                self.center,
            )
        else:
            multicrop = raw_rover.new_tensor(0.0)

        if student_patch_logits is not None and teacher_patch_logits is not None:
            ibot = ibot_patch_cross_entropy(
                student_patch_logits,
                teacher_patch_logits,
                self.student_temp,
                self.teacher_temp,
                self.center,
            )
        else:
            ibot = raw_rover.new_tensor(0.0)
        koleo = koleo_loss(torch.cat([student_rover["pooled"], student_positive["pooled"]], dim=0))
        raw = (
            raw_rover
            + raw_positive
            + self.cross_view_weight * cross_view
            + multicrop
            + self.ibot_weight * ibot
            + self.koleo_weight * koleo
        )
        cf, pos_sim, neg_sim = coarse_to_fine_contrastive_loss(
            student_rover["dense"],
            student_positive["dense"],
            student_negatives_dense,
            teacher_rover_dense=teacher_rover_dense,
            teacher_positive_dense=teacher_positive_dense,
            mask=mask,
            temperature=self.cf_temperature,
            kl_weight=self.cf_kl_weight,
        )
        total = raw + self.cf_weight * cf
        if update_center:
            center_logits = [teacher_rover_logits, teacher_positive_logits]
            if teacher_crop_logits is not None:
                center_logits.append(teacher_crop_logits.reshape(-1, teacher_crop_logits.shape[-1]))
            if teacher_patch_logits is not None and teacher_patch_logits.numel() > 0:
                center_logits.append(teacher_patch_logits)
            self.update_center(torch.cat(center_logits, dim=0))
        return {
            "loss": total,
            "raw_loss": raw.detach(),
            "cf_loss": cf.detach(),
            "multicrop_loss": multicrop.detach(),
            "ibot_loss": ibot.detach(),
            "koleo_loss": koleo.detach(),
            "cross_view_loss": cross_view.detach(),
            "pos_sim": pos_sim.detach(),
            "neg_sim": neg_sim.detach(),
        }
