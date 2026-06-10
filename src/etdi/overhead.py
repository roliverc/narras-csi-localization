"""Parameter-count summaries for the reported model configurations."""

from typing import Any

import numpy as np

from etdi.config import ExperimentConfig
from etdi.models import EdgeTriggeredLocalizationSystem
from etdi.models.pca import LinearProjectionLocalizationSystem, PCAProjector

METHOD_TRIGGERS = {
    "dense_reference": None,
    "uniform_random": None,
    "received_power": None,
    "latent_drift": None,
    "localization_only": "rnt",
    "etdi_stateless": "stateless",
    "etdi_ema": "ema",
    "etdi_rnt": "rnt",
}

def stored_parameter_count(model: Any) -> int:
    """Count trainable parameters plus non-trainable buffers stored by a module."""

    return int(
        sum(parameter.numel() for parameter in model.parameters())
        + sum(buffer.numel() for buffer in model.buffers())
    )

def _linear_projection_model(config: ExperimentConfig) -> LinearProjectionLocalizationSystem:
    carriers = config.dataset.target_subcarriers or 1024
    input_dim = 2 * 4 * carriers * 2
    latent_dim = config.model.encoder.latent_dim
    projector = PCAProjector(
        mean=np.zeros((input_dim,), dtype=np.float32),
        components=np.zeros((latent_dim, input_dim), dtype=np.float32),
    )
    return LinearProjectionLocalizationSystem(
        projector=projector,
        fusion_config=config.model.fusion,
        num_arrays=4,
        output_dim=config.model.localization_dim,
        chart_dim=config.model.chart_dim,
    )

def summarize_parameter_counts(config: ExperimentConfig) -> dict[str, int]:
    """Return total stored parameter counts for each reported configuration."""

    counts = {
        method: stored_parameter_count(
            EdgeTriggeredLocalizationSystem(config.model, num_arrays=4, trigger_name=trigger_name)
        )
        for method, trigger_name in METHOD_TRIGGERS.items()
    }
    counts["linear_projection_drift"] = stored_parameter_count(_linear_projection_model(config))
    return counts

def summarize_overheads(config: ExperimentConfig) -> dict[str, dict[str, int]]:
    return {method: {"total_parameters": value} for method, value in summarize_parameter_counts(config).items()}