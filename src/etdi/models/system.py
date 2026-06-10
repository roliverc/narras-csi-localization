"""Core ETDI neural network components for encoding, gating, and fusion."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from etdi.config import FusionConfig, ModelConfig, TriggerConfig

def straight_through_bernoulli(probabilities: Tensor) -> Tensor:
    """Sample Bernoulli actions while preserving gradients through probabilities."""

    sampled = torch.bernoulli(probabilities)

    return sampled + probabilities - probabilities.detach()

def threshold_gate(scores: Tensor, threshold: float) -> Tensor:
    """Convert scores to a hard binary action mask with an inclusive threshold."""

    return (scores >= threshold).to(scores.dtype)

def masked_softmax(logits: Tensor, mask: Tensor, dim: int) -> Tensor:
    """Apply softmax only over valid entries and renormalize the result."""

    negative_inf = torch.finfo(logits.dtype).min
    masked_logits = logits.masked_fill(~mask, negative_inf)
    weights = torch.softmax(masked_logits, dim=dim)
    weights = torch.where(mask, weights, torch.zeros_like(weights))
    normalizer = weights.sum(dim=dim, keepdim=True)
    return torch.where(normalizer > 0, weights / normalizer.clamp_min(1e-8), weights)

class SharedCSIEncoder(nn.Module):
    """Shared CNN backbone that maps per-array CSI tensors to latent vectors."""

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        encoder_cfg = model_config.encoder
        channels = [2, *encoder_cfg.conv_channels]
        blocks = []
        for index in range(len(encoder_cfg.conv_channels)):
            in_channels = channels[index]
            out_channels = channels[index + 1]
            kernel_size = encoder_cfg.kernel_sizes[index]
            stride = encoder_cfg.strides[index]
            blocks.extend(
                [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=(kernel_size[0] // 2, kernel_size[1] // 2),
                    ),

                    nn.GroupNorm(num_groups=min(8, out_channels), num_channels=out_channels),
                    nn.GELU(),
                ]
            )
        self.backbone = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 8))
        self.dropout = nn.Dropout(encoder_cfg.dropout)
        self.projection = nn.Linear(encoder_cfg.conv_channels[-1] * 8, encoder_cfg.latent_dim)

    def forward(self, features: Tensor) -> Tensor:
        """Encode CSI features shaped as `[B, T, A, H, W, C, 2]` into latents."""

        batch_size, seq_len, num_arrays, grid_rows, grid_cols, carriers, components = features.shape
        x = features.reshape(batch_size * seq_len * num_arrays, grid_rows * grid_cols, carriers, components)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.backbone(x)
        x = self.pool(x)
        x = self.dropout(x.flatten(start_dim=1))
        x = self.projection(x)
        return x.reshape(batch_size, seq_len, num_arrays, -1)

class StatelessTrigger(nn.Module):
    """Predict per-array report probabilities from the current latent alone."""

    def __init__(self, trigger_config: TriggerConfig, latent_dim: int) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(latent_dim, trigger_config.hidden_dim),
            nn.GELU(),
            nn.Linear(trigger_config.hidden_dim, 1),
        )

    def forward(
        self,
        latents: Tensor,
        stochastic: bool,
        threshold: float | None,
        initial_state: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], dict[str, Tensor]]:
        """Score each latent independently and emit report probabilities/actions."""

        logits = self.network(latents).squeeze(-1)
        probabilities = torch.sigmoid(logits)
        if threshold is not None:
            actions = threshold_gate(probabilities, threshold)
        elif stochastic:
            actions = straight_through_bernoulli(probabilities)
        else:
            actions = probabilities
        return probabilities, actions, {}, {}

class EMADriftTrigger(nn.Module):
    """Trigger that reports when the latent drifts away from an EMA reference."""

    def __init__(self, trigger_config: TriggerConfig, latent_dim: int) -> None:
        super().__init__()
        self.alpha = trigger_config.ema_alpha

        self.network = nn.Sequential(
            nn.Linear(1, trigger_config.hidden_dim),
            nn.GELU(),
            nn.Linear(trigger_config.hidden_dim, 1),
        )
        self.latent_dim = latent_dim

    def forward(
        self,
        latents: Tensor,
        stochastic: bool,
        threshold: float | None,
        initial_state: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], dict[str, Tensor]]:
        """Roll an EMA state through the sequence and gate on drift magnitude."""

        batch_size, seq_len, num_arrays, latent_dim = latents.shape

        if initial_state is not None and "ema" in initial_state:
            ema = initial_state["ema"]
        else:
            ema = latents.new_zeros(batch_size, num_arrays, latent_dim)
        probabilities = []
        actions = []
        drift_scores = []

        for step in range(seq_len):
            latent_t = latents[:, step]

            drift = torch.linalg.vector_norm(latent_t - ema, dim=-1, keepdim=True)

            logits = self.network(drift).squeeze(-1)
            prob_t = torch.sigmoid(logits)
            if threshold is not None:
                action_t = threshold_gate(prob_t, threshold)
            elif stochastic:
                action_t = straight_through_bernoulli(prob_t)
            else:
                action_t = prob_t

            ema = self.alpha * ema + (1.0 - self.alpha) * latent_t
            probabilities.append(prob_t)
            actions.append(action_t)
            drift_scores.append(drift.squeeze(-1))

        return (
            torch.stack(probabilities, dim=1),
            torch.stack(actions, dim=1),
            {"drift": torch.stack(drift_scores, dim=1)},
            {"ema": ema},
        )

class RecurrentNoveltyTrigger(nn.Module):
    """Recurrent trigger that combines novelty with a learned hidden state."""

    def __init__(self, trigger_config: TriggerConfig, latent_dim: int) -> None:
        super().__init__()

        self.gru = nn.GRUCell(latent_dim, trigger_config.hidden_dim)

        self.network = nn.Sequential(
            nn.Linear(trigger_config.hidden_dim + 1, trigger_config.hidden_dim),
            nn.GELU(),
            nn.Linear(trigger_config.hidden_dim, 1),
        )
        self.hidden_dim = trigger_config.hidden_dim
        self.latent_dim = latent_dim

    def forward(
        self,
        latents: Tensor,
        stochastic: bool,
        threshold: float | None,
        initial_state: dict[str, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor], dict[str, Tensor]]:
        """Carry trigger state forward across timesteps and emit report actions."""

        batch_size, seq_len, num_arrays, latent_dim = latents.shape

        if initial_state is not None and "hidden" in initial_state:
            hidden = initial_state["hidden"].reshape(batch_size * num_arrays, self.hidden_dim)
        else:
            hidden = latents.new_zeros(batch_size * num_arrays, self.hidden_dim)

        if initial_state is not None and "last_report" in initial_state:
            last_report = initial_state["last_report"]
        else:
            last_report = latents.new_zeros(batch_size, num_arrays, latent_dim)
        probabilities = []
        actions = []
        novelty_scores = []

        for step in range(seq_len):
            latent_t = latents[:, step]
            hidden = self.gru(
                latent_t.reshape(batch_size * num_arrays, latent_dim),
                hidden,
            )
            hidden_step = hidden.reshape(batch_size, num_arrays, self.hidden_dim)

            novelty = torch.linalg.vector_norm(latent_t - last_report, dim=-1, keepdim=True)
            logits = self.network(torch.cat([hidden_step, novelty], dim=-1)).squeeze(-1)
            prob_t = torch.sigmoid(logits)
            if threshold is not None:
                action_t = threshold_gate(prob_t, threshold)
            elif stochastic:
                action_t = straight_through_bernoulli(prob_t)
            else:
                action_t = prob_t

            action_expanded = action_t.unsqueeze(-1)
            last_report = action_expanded * latent_t + (1.0 - action_expanded) * last_report
            probabilities.append(prob_t)
            actions.append(action_t)
            novelty_scores.append(novelty.squeeze(-1))

        return (
            torch.stack(probabilities, dim=1),
            torch.stack(actions, dim=1),
            {"novelty": torch.stack(novelty_scores, dim=1)},
            {
                "hidden": hidden.reshape(batch_size, num_arrays, self.hidden_dim),
                "last_report": last_report,
            },
        )

class SetFusionNetwork(nn.Module):
    """Fuse the active array latents into pooled localization and chart outputs."""

    def __init__(self, fusion_config: FusionConfig, latent_dim: int, num_arrays: int, output_dim: int, chart_dim: int) -> None:
        super().__init__()

        augmented_dim = latent_dim + fusion_config.raa_embedding_dim

        self.raa_embedding = nn.Embedding(num_arrays, fusion_config.raa_embedding_dim)

        self.attention = nn.Sequential(
            nn.Linear(augmented_dim, fusion_config.set_hidden_dim),
            nn.GELU(),
            nn.Linear(fusion_config.set_hidden_dim, 1),
        )

        self.set_network = nn.Sequential(
            nn.Linear(augmented_dim, fusion_config.set_hidden_dim),
            nn.GELU(),
            nn.Linear(fusion_config.set_hidden_dim, fusion_config.pooled_dim),
        )

        self.default_representation = nn.Parameter(torch.zeros(fusion_config.pooled_dim))

        self.localization_head = nn.Sequential(
            nn.Linear(fusion_config.pooled_dim, fusion_config.set_hidden_dim),
            nn.GELU(),
            nn.Linear(fusion_config.set_hidden_dim, output_dim),
        )

        self.chart_head = nn.Sequential(
            nn.Linear(fusion_config.pooled_dim, fusion_config.set_hidden_dim),
            nn.GELU(),
            nn.Linear(fusion_config.set_hidden_dim, chart_dim),
        )

    def forward(self, latents: Tensor, active_mask: Tensor) -> dict[str, Tensor]:
        """Pool per-array latents with differentiable report gates."""

        batch_size, seq_len, num_arrays, latent_dim = latents.shape
        active_weights = active_mask.to(latents.dtype)
        array_ids = torch.arange(num_arrays, device=latents.device)
        array_embedding = self.raa_embedding(array_ids).view(1, 1, num_arrays, -1)
        augmented = torch.cat(
            [latents, array_embedding.expand(batch_size, seq_len, -1, -1)],
            dim=-1,
        )

        att_logits = self.attention(augmented).squeeze(-1)

        base_weights = torch.softmax(att_logits, dim=-1)

        gated_weights = base_weights * active_weights
        normalizer = gated_weights.sum(dim=-1, keepdim=True)

        weights = torch.where(
            normalizer > 0,
            gated_weights / normalizer.clamp_min(1e-8),
            torch.zeros_like(gated_weights),
        )
        set_latents = self.set_network(augmented)
        pooled = (weights.unsqueeze(-1) * set_latents).sum(dim=2)
    
        has_active = 1.0 - torch.prod(1.0 - active_weights, dim=-1, keepdim=True)
        default_rep = self.default_representation.view(1, 1, -1).expand(batch_size, seq_len, -1)
        pooled = has_active * pooled + (1.0 - has_active) * default_rep

        return {
            "pooled": pooled,
            "attention": weights,
            "position": self.localization_head(pooled),
            "chart": self.chart_head(pooled),
        }

@dataclass(slots=True)
class ForwardOutputs:
    """Structured outputs returned by ETDI systems after one forward pass."""

    latents: Tensor
    report_probabilities: Tensor
    report_actions: Tensor
    position: Tensor
    chart: Tensor
    pooled: Tensor
    attention: Tensor
    trigger_aux: dict[str, Tensor]
    final_trigger_state: dict[str, Tensor]

class EdgeTriggeredLocalizationSystem(nn.Module):
    """Full ETDI model composed of a shared encoder, trigger, and fusion head."""

    def __init__(
        self,
        model_config: ModelConfig,
        num_arrays: int,
        trigger_name: str | None,
    ) -> None:
        super().__init__()
        self.encoder = SharedCSIEncoder(model_config)
        latent_dim = model_config.encoder.latent_dim
        if trigger_name == "stateless":
            self.trigger = StatelessTrigger(model_config.trigger, latent_dim)
        elif trigger_name == "ema":
            self.trigger = EMADriftTrigger(model_config.trigger, latent_dim)
        elif trigger_name == "rnt":
            self.trigger = RecurrentNoveltyTrigger(model_config.trigger, latent_dim)
        elif trigger_name is None:
            self.trigger = None
        else:
            raise KeyError(f"Unknown trigger {trigger_name}.")
        self.fusion = SetFusionNetwork(
            fusion_config=model_config.fusion,
            latent_dim=latent_dim,
            num_arrays=num_arrays,
            output_dim=model_config.localization_dim,
            chart_dim=model_config.chart_dim,
        )

    def forward(
        self,
        features: Tensor,
        stochastic_gate: bool,
        threshold: float | None = None,
        external_probabilities: Tensor | None = None,
        external_actions: Tensor | None = None,
        csi_complex: Tensor | None = None,
        received_power_scores: Tensor | None = None,
        initial_trigger_state: dict[str, Tensor] | None = None,
    ) -> ForwardOutputs:
        """Encode features, choose reporting actions, and fuse active arrays."""

        latents = self.encoder(features)
        if external_probabilities is not None:
            report_probabilities = external_probabilities
            report_actions = (
                external_actions
                if external_actions is not None
                else external_probabilities
            )
            trigger_aux: dict[str, Tensor] = {}
            final_trigger_state: dict[str, Tensor] = {}
        elif self.trigger is None:
            report_probabilities = torch.ones(
                latents.shape[:-1],
                device=latents.device,
                dtype=latents.dtype,
            )
            report_actions = torch.ones_like(report_probabilities)
            trigger_aux = {}
            final_trigger_state = {}
        else:
            report_probabilities, report_actions, trigger_aux, final_trigger_state = self.trigger(
                latents=latents,
                stochastic=stochastic_gate,
                threshold=threshold,
                initial_state=initial_trigger_state,
            )

        return self.forward_from_latents(
            latents=latents,
            report_probabilities=report_probabilities,
            report_actions=report_actions,
            trigger_aux=trigger_aux,
            final_trigger_state=final_trigger_state,
        )

    def forward_from_latents(
        self,
        latents: Tensor,
        report_probabilities: Tensor,
        report_actions: Tensor,
        trigger_aux: dict[str, Tensor] | None = None,
        final_trigger_state: dict[str, Tensor] | None = None,
    ) -> ForwardOutputs:
        """Run only the fusion stack when latents and actions are already known."""

        fused = self.fusion(latents=latents, active_mask=report_actions)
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