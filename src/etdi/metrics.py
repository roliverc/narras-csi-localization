"""Evaluation helpers for localization accuracy, activity, and embedding geometry."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

@dataclass(slots=True)
class LocalizationSummary:
    """Aggregated Euclidean localization error statistics."""

    mean_error: float
    median_error: float
    p90_error: float

def _to_numpy(array: np.ndarray | torch.Tensor) -> np.ndarray:
    """Detach Torch tensors to CPU NumPy arrays and pass NumPy inputs through."""

    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)

def euclidean_errors(
    predictions: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Return per-sample Euclidean distances between predictions and targets."""

    predictions_np = _to_numpy(predictions)
    targets_np = _to_numpy(targets)
    return np.linalg.norm(predictions_np - targets_np, axis=-1)

def summarize_localization(
    predictions: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
) -> LocalizationSummary:
    """Summarize localization error with mean, median, and 90th percentile."""

    errors = euclidean_errors(predictions, targets)
    return LocalizationSummary(
        mean_error=float(np.mean(errors)),
        median_error=float(np.median(errors)),
        p90_error=float(np.percentile(errors, 90)),
    )

def summarize_activity(
    actions: np.ndarray | torch.Tensor,
    target_budget: int,
    lower_margin: float = 0.5,
    upper_margin: float = 0.25,
) -> dict[str, float]:
    """Summarize budget-cap behavior from realized per-timestep activity."""

    actions_np = _to_numpy(actions)

    activity = actions_np.sum(axis=-1)
    mean_activity = float(np.mean(activity))


    lower_bound = max(0.0, float(target_budget) - float(lower_margin))
    upper_bound = float(target_budget) + float(upper_margin)
    undershoot = np.clip(float(target_budget) - activity, a_min=0.0, a_max=None)
    overshoot = np.clip(activity - float(target_budget), a_min=0.0, a_max=None)


    budget_excess = max(mean_activity - float(target_budget), 0.0)
    budget_slack = max(float(target_budget) - mean_activity, 0.0)
    return {
        "mean_activity": mean_activity,
        "std_activity": float(np.std(activity, ddof=1)) if activity.size > 1 else 0.0,
        "budget_gap": float(budget_excess),
        "budget_excess": float(budget_excess),
        "budget_slack": float(budget_slack),
        "null_report_probability": float(np.mean(activity == 0)),
        "under_budget_probability": float(np.mean(activity < float(target_budget))),
        "over_budget_probability": float(np.mean(activity > float(target_budget))),
        "within_band_probability": float(np.mean((activity >= lower_bound) & (activity <= upper_bound))),
        "mean_undershoot": float(np.mean(undershoot)),
        "mean_overshoot": float(np.mean(overshoot)),
    }

def conditional_null_report_errors(
    predictions: np.ndarray | torch.Tensor,
    targets: np.ndarray | torch.Tensor,
    actions: np.ndarray | torch.Tensor,
) -> dict[str, float | None]:
    """Split localization error by whether a timestep reports any active arrays."""

    errors = euclidean_errors(predictions, targets)
    activity = _to_numpy(actions).sum(axis=-1)
    null_mask = activity == 0
    non_null_mask = ~null_mask
    return {
        "mean_error_null": None if not np.any(null_mask) else float(np.mean(errors[null_mask])),
        "mean_error_non_null": None
        if not np.any(non_null_mask)
        else float(np.mean(errors[non_null_mask])),
    }

def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    """Compute a dense Euclidean distance matrix."""

    squared_norms = np.sum(points * points, axis=1, keepdims=True)
    squared = squared_norms + squared_norms.T - 2.0 * points @ points.T
    np.maximum(squared, 0.0, out=squared)
    return np.sqrt(squared)

def _rank_matrix(distances: np.ndarray) -> np.ndarray:
    """Convert a distance matrix into per-row nearest-neighbor ranks."""

    order = np.argsort(distances, axis=1)
    ranks = np.empty_like(order)
    row_indices = np.arange(distances.shape[0])[:, None]
    ranks[row_indices, order] = np.arange(distances.shape[1])[None, :]
    return ranks

def trustworthiness(
    original: np.ndarray | torch.Tensor,
    embedded: np.ndarray | torch.Tensor,
    neighbors: int,
) -> float:
    """Compute the standard trustworthiness score for an embedding."""

    x = _to_numpy(original)
    y = _to_numpy(embedded)
    n = x.shape[0]
    if n <= neighbors + 1:
        return 1.0
    dist_x = _pairwise_distances(x)
    dist_y = _pairwise_distances(y)
    rank_x = _rank_matrix(dist_x)

    # nn_x are the true physical neighbors
    # nn_y are the neighbors in chart space
    nn_x = np.argsort(dist_x, axis=1)[:, 1 : neighbors + 1]
    nn_y = np.argsort(dist_y, axis=1)[:, 1 : neighbors + 1]

    penalty = 0.0
    for index in range(n):
        # these are false neighbors, that is, they are points that appear close in the embedding
        # but are not close in physical space.
        u_set = np.setdiff1d(nn_y[index], nn_x[index], assume_unique=False)

        # false neighbors are penalized more if they are very far away in original space
        penalty += np.sum(rank_x[index, u_set] - neighbors)
    normalizer = n * neighbors * (2 * n - 3 * neighbors - 1)

    return float(1.0 - (2.0 / normalizer) * penalty)

def continuity(
    original: np.ndarray | torch.Tensor,
    embedded: np.ndarray | torch.Tensor,
    neighbors: int,
) -> float:
    """Compute the continuity score for an embedding."""

    x = _to_numpy(original)
    y = _to_numpy(embedded)
    n = x.shape[0]
    if n <= neighbors + 1:
        return 1.0
    dist_x = _pairwise_distances(x)
    dist_y = _pairwise_distances(y)
    rank_y = _rank_matrix(dist_y)
    nn_x = np.argsort(dist_x, axis=1)[:, 1 : neighbors + 1]
    nn_y = np.argsort(dist_y, axis=1)[:, 1 : neighbors + 1]

    penalty = 0.0
    for index in range(n):
        # these are missing neighbors, that is, physically close points that 
        # the embedding separates.
        v_set = np.setdiff1d(nn_x[index], nn_y[index], assume_unique=False)

        # the penalty grows when true neighbors are pushed far away in chart space.
        penalty += np.sum(rank_y[index, v_set] - neighbors)
    normalizer = n * neighbors * (2 * n - 3 * neighbors - 1)
    return float(1.0 - (2.0 / normalizer) * penalty)

def kruskal_stress(
    original: np.ndarray | torch.Tensor,
    embedded: np.ndarray | torch.Tensor,
) -> float:
    """Compute Kruskal's stress-1 after optimal global rescaling of the embedding."""

    x = _to_numpy(original)
    y = _to_numpy(embedded)
    if x.shape[0] <= 1 or y.shape[0] <= 1:
        return 0.0

    dist_x = _pairwise_distances(x)
    dist_y = _pairwise_distances(y)
   
    denominator = float(np.sum(dist_x * dist_x))
    if denominator <= 1e-12:
        return 0.0

    scale_denominator = float(np.sum(dist_y * dist_y))
    if scale_denominator <= 1e-12:
        return 1.0
    

    beta = float(np.sum(dist_x * dist_y) / scale_denominator)


    residual = dist_x - beta * dist_y
    return float(np.sqrt(np.sum(residual * residual) / denominator))

def parameter_count(module: torch.nn.Module) -> int:
    """Count trainable and frozen parameters stored on a Torch module."""

    return int(sum(parameter.numel() for parameter in module.parameters()))

def spatial_grid_statistics(
    positions: np.ndarray | torch.Tensor,
    values: np.ndarray | torch.Tensor,
    grid_size: int,
) -> dict[str, Any]:
    """Aggregate scalar values into a 2-D spatial grid over XY coordinates."""

    positions_np = _to_numpy(positions)
    values_np = _to_numpy(values)
    if positions_np.size == 0 or values_np.size == 0:
        default_edges = np.linspace(0.0, 1.0, grid_size + 1, dtype=np.float64)
        return {
            "x_edges": default_edges.tolist(),
            "y_edges": default_edges.tolist(),
            "mean": [[None for _ in range(grid_size)] for _ in range(grid_size)],
            "count": np.zeros((grid_size, grid_size), dtype=np.int64).tolist(),
        }

    xy = positions_np[:, :2]
    values_flat = values_np.reshape(-1)

    min_xy = xy.min(axis=0)
    max_xy = xy.max(axis=0)

    edges_x = np.linspace(min_xy[0], max_xy[0], grid_size + 1)
    edges_y = np.linspace(min_xy[1], max_xy[1], grid_size + 1)

    grid_sum = np.zeros((grid_size, grid_size), dtype=np.float64)
    grid_count = np.zeros((grid_size, grid_size), dtype=np.int64)


    x_index = np.clip(np.searchsorted(edges_x, xy[:, 0], side="right") - 1, 0, grid_size - 1)
    y_index = np.clip(np.searchsorted(edges_y, xy[:, 1], side="right") - 1, 0, grid_size - 1)

    for row, col, value in zip(y_index, x_index, values_flat):
        grid_sum[row, col] += float(value)
        grid_count[row, col] += 1

    grid_mean: list[list[float | None]] = []
    for row in range(grid_size):
        grid_mean.append(
            [
                None if grid_count[row, col] == 0 else float(grid_sum[row, col] / grid_count[row, col])
                for col in range(grid_size)
            ]
        )

    return {
        "x_edges": edges_x.tolist(),
        "y_edges": edges_y.tolist(),
        "mean": grid_mean,
        "count": grid_count.tolist(),
    }