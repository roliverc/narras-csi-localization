"""PCA-based linear projection baselines that reuse the ETDI fusion head."""

import numpy as np
import torch
from torch import Tensor, nn

from etdi.config import FusionConfig
from .system import ForwardOutputs, SetFusionNetwork

def fit_pca_projection(
    flattened_features: np.ndarray,
    latent_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a PCA basis with SVD and return the mean plus leading components."""

    mean = flattened_features.mean(axis=0, keepdims=True)
    centered = flattened_features - mean
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    components = vh[:latent_dim].astype(np.float32)
    return mean.squeeze(0).astype(np.float32), components

class PCAProjector(nn.Module):
    """Fixed linear projection module built from a precomputed PCA basis."""

    def __init__(self, mean: np.ndarray, components: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("mean", torch.from_numpy(mean.astype(np.float32)))
        self.register_buffer("components", torch.from_numpy(components.astype(np.float32)))

    def forward(self, features: Tensor) -> Tensor:
        """Project flattened CSI features into the PCA latent space."""

        batch_size, seq_len, num_arrays, grid_rows, grid_cols, carriers, components = features.shape
        flattened = features.reshape(
            batch_size * seq_len * num_arrays,
            grid_rows * grid_cols * carriers * components,
        )
        centered = flattened - self.mean
        projected = centered @ self.components.T
        return projected.reshape(batch_size, seq_len, num_arrays, -1)

class LinearProjectionLocalizationSystem(nn.Module):
    """Dense baseline that replaces the CNN encoder with a fixed PCA projector."""

    def __init__(
        self,
        projector: PCAProjector,
        fusion_config: FusionConfig,
        num_arrays: int,
        output_dim: int,
        chart_dim: int,
    ) -> None:
        super().__init__()
        self.projector = projector

        self.fusion = SetFusionNetwork(
            fusion_config=fusion_config,
            latent_dim=int(projector.components.shape[0]),
            num_arrays=num_arrays,
            output_dim=output_dim,
            chart_dim=chart_dim,
        )

    def forward(
        self,
        features: Tensor,
        stochastic_gate: bool = False,
        threshold: float | None = None,
        external_probabilities: Tensor | None = None,
        external_actions: Tensor | None = None,
        initial_trigger_state: dict[str, Tensor] | None = None,
    ) -> ForwardOutputs:
        """Project features, apply optional external actions, and fuse reports."""

        del stochastic_gate, threshold, initial_trigger_state
        latents = self.projector(features)

        if external_probabilities is not None:
            report_probabilities = external_probabilities
            report_actions = (
                external_actions
                if external_actions is not None
                else external_probabilities
            )
        else:
            report_probabilities = torch.ones(
                latents.shape[:-1],
                device=latents.device,
                dtype=latents.dtype,
            )
            report_actions = torch.ones_like(report_probabilities)
        return self.forward_from_latents(
            latents=latents,
            report_probabilities=report_probabilities,
            report_actions=report_actions,
        )

    def forward_from_latents(
        self,
        latents: Tensor,
        report_probabilities: Tensor,
        report_actions: Tensor,
        trigger_aux: dict[str, Tensor] | None = None,
        final_trigger_state: dict[str, Tensor] | None = None,
    ) -> ForwardOutputs:
        """Reuse the shared fusion head when latents are already available."""

        fused = self.fusion(latents=latents, active_mask=report_actions > 0.5)

        return ForwardOutputs(
            latents=latents,
            report_probabilities=report_probabilities,
            report_actions=report_actions,
            position=fused["position"],
            chart=fused["chart"],
            pooled=fused["pooled"],
            attention=fused["attention"],
            trigger_aux={} if trigger_aux is None else trigger_aux,
            final_trigger_state={} if final_trigger_state is None else final_trigger_state,
        )