"""Loss terms used to train dense and edge-triggered localization models."""

import torch
from torch import Tensor
import torch.nn.functional as F

def localization_mse_loss(
    predictions: Tensor,
    targets: Tensor,
    label_mask: Tensor,
    sequence_mask: Tensor,
) -> Tensor:
    """Compute the mean squared localization error on valid labeled samples."""

    valid_mask = label_mask & sequence_mask
    if not torch.any(valid_mask):
        return predictions.new_zeros(())
    squared_error = torch.sum((predictions - targets) ** 2, dim=-1)

    return squared_error[valid_mask].mean()

def masked_feature_mse_loss(
    predictions: Tensor,
    targets: Tensor,
    sequence_mask: Tensor,
    label_mask: Tensor | None = None,
) -> Tensor:
    """Compute mean squared feature error over valid timesteps and optional labels."""

    valid_mask = sequence_mask if label_mask is None else (sequence_mask & label_mask)
    if not torch.any(valid_mask):
        return predictions.new_zeros(())

    squared_error = torch.mean((predictions - targets) ** 2, dim=-1)
    return squared_error[valid_mask].mean()

def masked_probability_bce_loss(
    probabilities: Tensor,
    targets: Tensor,
    sequence_mask: Tensor,
    label_mask: Tensor | None = None,
) -> Tensor:
    """Compute BCE on probability targets over valid timesteps only."""

    valid_mask = sequence_mask.bool() if label_mask is None else (sequence_mask.bool() & label_mask.bool())
    if not torch.any(valid_mask):
        return probabilities.new_zeros(())
    return F.binary_cross_entropy(
        probabilities[valid_mask].clamp(1e-6, 1.0 - 1e-6),
        targets[valid_mask].clamp(1e-6, 1.0 - 1e-6),
    )

def channel_chart_contrastive_loss(
    chart_embeddings: Tensor,
    teacher_neighbors: Tensor | None,
    teacher_distances: Tensor | None,
    sequence_mask: Tensor,
    tau: float,
    sigma_cc: float,
) -> Tensor:
    """Match chart neighborhoods to the teacher graph with an InfoNCE-style loss."""

    if teacher_neighbors is None or teacher_distances is None:
        return chart_embeddings.new_zeros(())

    losses = []
    batch_size = chart_embeddings.shape[0]

    for batch_index in range(batch_size):

        valid_length = int(sequence_mask[batch_index].sum().item())
        if valid_length <= 1:
            continue
        
        embedding = chart_embeddings[batch_index, :valid_length]
        normalized = F.normalize(embedding, p=2, dim=-1)
        similarity = normalized @ normalized.T
        similarity = similarity / tau
        exp_similarity = torch.exp(similarity)
        diagonal_mask = ~torch.eye(valid_length, dtype=torch.bool, device=exp_similarity.device)
        exp_similarity = exp_similarity * diagonal_mask
        denominator = exp_similarity.sum(dim=1)

        neighbors = teacher_neighbors[batch_index, :valid_length]
        distances = teacher_distances[batch_index, :valid_length]
        valid_neighbor_mask = (neighbors >= 0) & (neighbors < valid_length)

        # For each anchor...
        for anchor_index in range(valid_length):
            anchor_mask = valid_neighbor_mask[anchor_index]
            if not torch.any(anchor_mask):
                continue
            anchor_neighbors = neighbors[anchor_index, anchor_mask]
            anchor_distances = distances[anchor_index, anchor_mask]

            # closer teacher neighbors get higher weight
            weights = torch.softmax(-anchor_distances / sigma_cc, dim=0)

            numerator = torch.sum(weights * exp_similarity[anchor_index, anchor_neighbors])
            denom = denominator[anchor_index].clamp_min(1e-8)
            losses.append(-torch.log(numerator.clamp_min(1e-8) / denom))

    if not losses:
        return chart_embeddings.new_zeros(())
    return torch.stack(losses).mean()

def activity_constraint_surrogate(
    report_probabilities: Tensor,
    sequence_mask: Tensor,
    target_budget: int,
) -> Tensor:
    """Measure how far the expected reporting activity is from the target budget."""

    valid_count = sequence_mask.sum().clamp_min(1)
    masked_probabilities = report_probabilities * sequence_mask.unsqueeze(-1)
    average_activity = masked_probabilities.sum() / valid_count
    return average_activity - float(target_budget)

def activity_band_penalty(
    report_probabilities: Tensor,
    sequence_mask: Tensor,
    target_budget: int | float,
    lower_margin: float,
    upper_margin: float,
    underuse_weight: float = 1.0,
    overuse_weight: float = 1.0,
    mean_activity_upper_bound: float | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Penalize expected activity outside a target band and optional batch-mean cap."""

    valid_mask = sequence_mask.bool()
    if not torch.any(valid_mask):
        zero = report_probabilities.new_zeros(())
        return zero, zero, zero, zero

    expected_activity = report_probabilities.sum(dim=-1)
    valid_activity = expected_activity[valid_mask]

    lower_bound = max(0.0, float(target_budget) - float(lower_margin))
    upper_bound = float(target_budget) + float(upper_margin)
    underuse_gap = (lower_bound - valid_activity).clamp_min(0.0)
    overuse_gap = (valid_activity - upper_bound).clamp_min(0.0)
    mean_activity = valid_activity.mean()

    penalty = underuse_weight * underuse_gap.square() + overuse_weight * overuse_gap.square()
    mean_cap_penalty = report_probabilities.new_zeros(())

    if mean_activity_upper_bound is not None:
        mean_cap_gap = (mean_activity - float(mean_activity_upper_bound)).clamp_min(0.0)
        mean_cap_penalty = overuse_weight * mean_cap_gap.square()

    return penalty.mean() + mean_cap_penalty, mean_activity, underuse_gap.mean(), overuse_gap.mean()

def null_report_penalty(
    report_probabilities: Tensor,
    sequence_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Penalize timesteps whose expected all-silent probability is high."""
    
    valid_mask = sequence_mask.bool()
    if not torch.any(valid_mask):
        zero = report_probabilities.new_zeros(())
        return zero, zero

    valid_probabilities = report_probabilities[valid_mask]
    null_probability = torch.prod(1.0 - valid_probabilities, dim=-1)
    penalty = null_probability.mean()
    return penalty, penalty