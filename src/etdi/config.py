"""Experiment configuration dataclasses and TOML loading helpers."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib

METHOD_PRESETS: dict[str, list[str]] = {
    "core": [
        "dense_reference",
        "uniform_random",
        "received_power",
        "latent_drift",
        "linear_projection_drift",
        "localization_only",
        "etdi_stateless",
        "etdi_ema",
        "etdi_rnt",
    ],
}

DEFAULT_METHODS = METHOD_PRESETS["core"]
KNOWN_METHODS = frozenset(method for methods in METHOD_PRESETS.values() for method in methods)

@dataclass(slots=True)
class DatasetConfig:
    """Dataset paths, trajectory splits, preprocessing, and download options."""

    raw_dir: Path
    processed_dir: Path
    trajectory_ids: list[str]

    train_trajectories: list[str] = field(default_factory=list)
    val_trajectories: list[str] = field(default_factory=list)
    test_trajectories: list[str] = field(default_factory=list)

    labeled_train_trajectories: list[str] = field(default_factory=list)
    unlabeled_train_trajectories: list[str] = field(default_factory=list)
    visible_label_fraction: float = 0.2

    random_seed: int = 7

    target_subcarriers: int | None = None

    apply_reference_compensation: bool = True
    apply_common_phase_slope_correction: bool = True

    standardize: bool = True
    standardize_per_component: bool = True

    teacher_neighbors: int = 10
    teacher_temperature: float = 0.1

    auto_download: bool = True
    download_timeout_seconds: int = 120
    download_verify_ssl: bool = True
    download_allow_insecure_fallback: bool = True
    download_max_retries: int = 3
    download_retry_backoff_seconds: float = 3.0
    verify_existing_downloads: bool = True
    dataverse_base_url: str = "https://darus.uni-stuttgart.de"
    dataset_persistent_id: str = "doi:10.18419/DARUS-2854"
    offset_base_url: str = "https://dichasus.inue.uni-stuttgart.de/datasets/data/dichasus-cf0x"

@dataclass(slots=True)
class EncoderConfig:
    """Hyperparameters for the shared CSI encoder backbone."""

    latent_dim: int = 64

    conv_channels: list[int] = field(default_factory=lambda: [32, 64, 128])

    kernel_sizes: list[tuple[int, int]] = field(
        default_factory=lambda: [(3, 7), (3, 5), (3, 5)]
    )
    strides: list[tuple[int, int]] = field(
        default_factory=lambda: [(1, 2), (2, 2), (2, 2)]
    )

    dropout: float = 0.1

@dataclass(slots=True)
class TriggerConfig:
    """Hyperparameters for the edge reporting trigger modules."""

    hidden_dim: int = 64

    ema_alpha: float = 0.9

    threshold_grid_size: int = 1001

    stochastic_training: bool = True

@dataclass(slots=True)
class FusionConfig:
    """Hyperparameters for set fusion over the active arrays."""

    raa_embedding_dim: int = 16

    set_hidden_dim: int = 128
    pooled_dim: int = 128

@dataclass(slots=True)
class ModelConfig:
    """Top-level model architecture settings."""

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)

    chart_dim: int = 3
    localization_dim: int = 3

@dataclass(slots=True)
class TrainingConfig:
    """Optimizer, batching, and training-loop settings."""
    
    budgets: list[int] = field(default_factory=lambda: [1, 2, 3, 4])

    batch_size: int = 1
    sequence_length: int = 32

    sparse_sequence_length: int | None = None
    train_window_stride: int = 32
    sparse_train_window_stride: int | None = None
    eval_window_stride: int = 32
    pca_max_samples: int = 8192

    epochs: int = 50
    dense_epochs: int = 50
    dense_early_stopping_patience: int = 24
    sparse_epochs: int = 50
    learning_rate: float = 1e-3
    dense_scheduler_factor: float = 0.5
    dense_scheduler_patience: int = 8
    dense_scheduler_min_lr: float = 1e-5
    sparse_scheduler_factor: float = 0.5
    sparse_scheduler_patience: int = 8
    sparse_scheduler_min_lr: float = 5e-6
    sparse_trigger_learning_rate: float = 1e-3
    sparse_fusion_learning_rate: float = 1e-4
    sparse_encoder_learning_rate: float = 5e-5

    unlabeled_auxiliary_batch_ratio: float = 0.5
    unlabeled_auxiliary_chart_weight: float = 1.0

    teacher_pooled_distillation_weight: float = 1.0
    teacher_chart_distillation_weight: float = 0.5
    teacher_position_distillation_weight: float = 0.5
    weight_decay: float = 1e-4
    clip_grad_norm: float = 5.0
    lambda_cc: float = 1.0
    tau: float = 0.2
    sigma_cc: float = 0.1

    activity_dual_lr: float = 0.05

    activity_band_lower_margin: float = 0.5
    activity_band_upper_margin: float = 0.25
    sparse_full_budget_activity_slack: float = 0.05
    activity_band_weight: float = 1.0
    activity_underuse_weight: float = 1.0
    activity_overuse_weight: float = 2.0

    null_report_penalty_weight: float = 0.25
    activity_underuse_anneal_end_epoch: int = 50

    threshold_search_candidate_count: int = 25
    threshold_calibration_geometry_weight: float = 0.1
    selection_activity_target_weight: float = 0.0
    lambda0_activity_target_weight_override: float | None = None
    selection_full_budget_activity_cap_weight: float = 1.0
    lambda0_full_budget_activity_slack_override: float | None = None
    lambda0_full_budget_activity_cap_weight_override: float | None = None
    lambda0_full_budget_activity_floor_slack_override: float | None = None
    lambda0_full_budget_activity_floor_weight_override: float | None = None

    selection_max_null_report_probability: float = 0.05
    selection_null_report_weight: float = 2.0

    sparse_warm_start_from_dense: bool = True
    sparse_trigger_warmup_epochs: int = 5
    sparse_encoder_unfreeze_epoch: int = 40
    sparse_early_stopping_start_epoch: int = 50
    sparse_early_stopping_patience: int = 24
    selection_geometry_weight: float = 0.1
    chart_selection_localization_weight: float = 0.05
    chart_selection_budget_gap_weight: float = 0.25
    sparse_scheduler_chart_weight: float = 0.25
    early_stopping_patience: int = 24
    device: str = "cuda"
    num_workers: int = 0

@dataclass(slots=True)
class EvaluationConfig:
    """Metrics and artifact settings used during evaluation."""

    trustworthiness_neighbors: list[int] = field(default_factory=lambda: [5, 10, 20])
    continuity_neighbors: list[int] = field(default_factory=lambda: [5, 10, 20])

    spatial_grid_size: int = 40
    activity_band_lower_margin: float = 0.5
    activity_band_upper_margin: float = 0.25

    save_per_sample_outputs: bool = True

@dataclass(slots=True)
class TrackingConfig:
    """Settings for local metric logging and optional wandb reporting."""

    enable_local: bool = True
    enable_wandb: bool = False
    wandb_project: str = "etdi-dichasus"
    wandb_entity: str | None = None
    wandb_mode: str = "online"

    eval_every_epochs: int = 1

    evaluate_train_split: bool = False
    evaluate_test_split: bool = False

@dataclass(slots=True)
class ArtifactConfig:
    """Locations and rendering options for experiment outputs."""

    runs_dir: Path
    artifacts_dir: Path
    shared_cache_dir: Path
    dpi: int = 600

@dataclass(slots=True)
class ExperimentConfig:
    """Complete configuration bundle for dataset prep, training, and artifacts."""

    dataset: DatasetConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    artifacts: ArtifactConfig | None = None
    methods: list[str] = field(default_factory=lambda: list(DEFAULT_METHODS))
    seeds: list[int] = field(default_factory=lambda: [7])

def _to_path(value: str | Path) -> Path:
    """Normalize a path-like config value to a `Path` instance."""

    return value if isinstance(value, Path) else Path(value)

def _sanitize_execution_tag(value: str) -> str:
    """Normalize an execution tag so it is safe to append to output paths."""

    sanitized = "".join(char if char.isalnum() or char in "._-" else "_" for char in value.strip())
    sanitized = sanitized.strip("._-")
    return sanitized or "run"

def _apply_execution_tag(path: Path) -> Path:
    """Namespace one artifact path under the current execution tag when configured."""

    execution_tag = os.environ.get("ETDI_EXECUTION_TAG", "").strip()
    if not execution_tag:
        return path
    return path / _sanitize_execution_tag(execution_tag)

def _validate_dataset_config(config: DatasetConfig) -> DatasetConfig:
    """Check that every trajectory belongs to exactly one configured split."""

    if config.labeled_train_trajectories or config.unlabeled_train_trajectories:
        groups = {
            "labeled_train": set(config.labeled_train_trajectories),
            "unlabeled_train": set(config.unlabeled_train_trajectories),
            "val": set(config.val_trajectories),
            "test": set(config.test_trajectories),
        }
    else:
        groups = {
            "train": set(config.train_trajectories),
            "val": set(config.val_trajectories),
            "test": set(config.test_trajectories),
        }

    declared = set(config.trajectory_ids)
    assigned: set[str] = set()
    for name, group in groups.items():
        # it checks that overlap = assigned & group
        # so no trajectory appears in multiple groups.
        overlap = assigned & group
        if overlap:
            overlap_list = ", ".join(sorted(overlap))
            raise ValueError(f"Dataset trajectories overlap across groups: {overlap_list} already assigned before {name}.")
        
        # No split references a trajectory missing from trajectory_ids
        unknown = group - declared
        if unknown:
            unknown_list = ", ".join(sorted(unknown))
            raise ValueError(f"Dataset group {name} references unknown trajectory ids: {unknown_list}.")
        assigned |= group

    # No split references a trajectory missing from trajectory_ids
    # every declared trajectory must be assigned.
    missing = declared - assigned
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Some trajectory_ids are unassigned: {missing_list}.")
    return config


def _load_dataset_config(raw: dict) -> DatasetConfig:
    """Construct and validate `DatasetConfig` from raw TOML data."""

    return _validate_dataset_config(DatasetConfig(
        raw_dir=_to_path(raw["raw_dir"]),
        processed_dir=_to_path(raw["processed_dir"]),
        trajectory_ids=list(raw["trajectory_ids"]),
        train_trajectories=list(raw.get("train_trajectories", [])),
        val_trajectories=list(raw.get("val_trajectories", [])),
        test_trajectories=list(raw.get("test_trajectories", [])),
        labeled_train_trajectories=list(raw.get("labeled_train_trajectories", [])),
        unlabeled_train_trajectories=list(raw.get("unlabeled_train_trajectories", [])),
        visible_label_fraction=float(raw.get("visible_label_fraction", 0.2)),
        random_seed=int(raw.get("random_seed", 7)),
        target_subcarriers=raw.get("target_subcarriers"),
        apply_reference_compensation=bool(
            raw.get("apply_reference_compensation", True)
        ),
        apply_common_phase_slope_correction=bool(
            raw.get("apply_common_phase_slope_correction", True)
        ),
        standardize=bool(raw.get("standardize", True)),
        standardize_per_component=bool(raw.get("standardize_per_component", True)),
        teacher_neighbors=int(raw.get("teacher_neighbors", 10)),
        teacher_temperature=float(raw.get("teacher_temperature", 0.1)),
        auto_download=bool(raw.get("auto_download", True)),
        download_timeout_seconds=int(raw.get("download_timeout_seconds", 120)),
        download_verify_ssl=bool(raw.get("download_verify_ssl", True)),
        download_allow_insecure_fallback=bool(raw.get("download_allow_insecure_fallback", True)),
        download_max_retries=int(raw.get("download_max_retries", 3)),
        download_retry_backoff_seconds=float(raw.get("download_retry_backoff_seconds", 3.0)),
        verify_existing_downloads=bool(raw.get("verify_existing_downloads", True)),
        dataverse_base_url=str(raw.get("dataverse_base_url", "https://darus.uni-stuttgart.de")),
        dataset_persistent_id=str(raw.get("dataset_persistent_id", "doi:10.18419/DARUS-2854")),
        offset_base_url=str(
            raw.get(
                "offset_base_url",
                "https://dichasus.inue.uni-stuttgart.de/datasets/data/dichasus-cf0x",
            )
        ),
    ))

def _load_encoder_config(raw: dict) -> EncoderConfig:
    """Build `EncoderConfig` with defaults for missing keys."""

    return EncoderConfig(
        latent_dim=int(raw.get("latent_dim", 64)),
        conv_channels=[int(value) for value in raw.get("conv_channels", [32, 64, 128])],
        kernel_sizes=[
            (int(pair[0]), int(pair[1]))
            for pair in raw.get("kernel_sizes", [(3, 7), (3, 5), (3, 5)])
        ],
        strides=[
            (int(pair[0]), int(pair[1]))
            for pair in raw.get("strides", [(1, 2), (2, 2), (2, 2)])
        ],
        dropout=float(raw.get("dropout", 0.1)),
    )

def _load_trigger_config(raw: dict) -> TriggerConfig:
    """Build `TriggerConfig` with defaults for missing keys."""

    return TriggerConfig(
        hidden_dim=int(raw.get("hidden_dim", 64)),
        ema_alpha=float(raw.get("ema_alpha", 0.9)),
        threshold_grid_size=int(raw.get("threshold_grid_size", 1001)),
        stochastic_training=bool(raw.get("stochastic_training", True)),
    )

def _load_fusion_config(raw: dict) -> FusionConfig:
    """Build `FusionConfig` with defaults for missing keys."""

    return FusionConfig(
        raa_embedding_dim=int(raw.get("raa_embedding_dim", 16)),
        set_hidden_dim=int(raw.get("set_hidden_dim", 128)),
        pooled_dim=int(raw.get("pooled_dim", 128)),
    )

def _load_model_config(raw: dict) -> ModelConfig:
    """Build `ModelConfig` including nested encoder, trigger, and fusion blocks."""

    return ModelConfig(
        encoder=_load_encoder_config(raw.get("encoder", {})),
        trigger=_load_trigger_config(raw.get("trigger", {})),
        fusion=_load_fusion_config(raw.get("fusion", {})),
        chart_dim=int(raw.get("chart_dim", 3)),
        localization_dim=int(raw.get("localization_dim", 3)),
    )

def _load_training_config(raw: dict) -> TrainingConfig:
    """Build `TrainingConfig` with defaults for missing keys."""

    base_epochs = int(raw.get("epochs", 50))
    base_learning_rate = float(raw.get("learning_rate", 1e-3))
    sparse_epochs = int(raw.get("sparse_epochs", base_epochs))

    # If not specified, then the encoder is unfrozen during the
    # middle of training.
    sparse_encoder_unfreeze_epoch = int(raw.get("sparse_encoder_unfreeze_epoch", max(1, base_epochs // 2)))

    # Sparse early stopping starts only after the encoder has had some time to update.
    # This avoids stopping during the warmup/frozen stage.
    sparse_early_stopping_patience = int(
        raw.get("sparse_early_stopping_patience", raw.get("early_stopping_patience", 24))
    )

    sparse_early_stopping_start_epoch = int(
        raw.get(
            "sparse_early_stopping_start_epoch",
            max(sparse_encoder_unfreeze_epoch + 10, min(sparse_epochs, 50)),
        )
    )
    return TrainingConfig(
        budgets=[int(value) for value in raw.get("budgets", [1, 2, 3, 4])],
        batch_size=int(raw.get("batch_size", 1)),
        sequence_length=int(raw.get("sequence_length", 32)),
        sparse_sequence_length=(
            None
            if raw.get("sparse_sequence_length") is None
            else int(raw["sparse_sequence_length"])
        ),
        train_window_stride=int(raw.get("train_window_stride", 32)),
        sparse_train_window_stride=(
            None
            if raw.get("sparse_train_window_stride") is None
            else int(raw["sparse_train_window_stride"])
        ),
        eval_window_stride=int(raw.get("eval_window_stride", 32)),
        pca_max_samples=int(raw.get("pca_max_samples", 8192)),
        epochs=base_epochs,
        dense_epochs=int(raw.get("dense_epochs", base_epochs)),
        dense_early_stopping_patience=int(raw.get("dense_early_stopping_patience", max(8, base_epochs // 2))),
        sparse_epochs=sparse_epochs,
        learning_rate=base_learning_rate,
        dense_scheduler_factor=float(raw.get("dense_scheduler_factor", 0.5)),
        dense_scheduler_patience=int(raw.get("dense_scheduler_patience", 8)),
        dense_scheduler_min_lr=float(raw.get("dense_scheduler_min_lr", max(1e-6, base_learning_rate * 0.01))),
        sparse_scheduler_factor=float(raw.get("sparse_scheduler_factor", 0.5)),
        sparse_scheduler_patience=int(raw.get("sparse_scheduler_patience", 8)),
        sparse_scheduler_min_lr=float(raw.get("sparse_scheduler_min_lr", max(1e-6, base_learning_rate * 0.005))),
        sparse_trigger_learning_rate=float(raw.get("sparse_trigger_learning_rate", base_learning_rate)),
        sparse_fusion_learning_rate=float(raw.get("sparse_fusion_learning_rate", base_learning_rate * 0.1)),
        sparse_encoder_learning_rate=float(raw.get("sparse_encoder_learning_rate", base_learning_rate * 0.05)),
        unlabeled_auxiliary_batch_ratio=float(raw.get("unlabeled_auxiliary_batch_ratio", 0.5)),
        unlabeled_auxiliary_chart_weight=float(raw.get("unlabeled_auxiliary_chart_weight", 1.0)),
        teacher_pooled_distillation_weight=float(raw.get("teacher_pooled_distillation_weight", 1.0)),
        teacher_chart_distillation_weight=float(raw.get("teacher_chart_distillation_weight", 0.5)),
        teacher_position_distillation_weight=float(raw.get("teacher_position_distillation_weight", 0.5)),
        weight_decay=float(raw.get("weight_decay", 1e-4)),
        clip_grad_norm=float(raw.get("clip_grad_norm", 5.0)),
        lambda_cc=float(raw.get("lambda_cc", 1.0)),
        tau=float(raw.get("tau", 0.2)),
        sigma_cc=float(raw.get("sigma_cc", 0.1)),
        activity_dual_lr=float(raw.get("activity_dual_lr", 0.05)),
        activity_band_lower_margin=float(raw.get("activity_band_lower_margin", 0.5)),
        activity_band_upper_margin=float(raw.get("activity_band_upper_margin", 0.25)),
        sparse_full_budget_activity_slack=float(raw.get("sparse_full_budget_activity_slack", 0.05)),
        activity_band_weight=float(raw.get("activity_band_weight", 1.0)),
        activity_underuse_weight=float(raw.get("activity_underuse_weight", 1.0)),
        activity_overuse_weight=float(raw.get("activity_overuse_weight", 2.0)),
        null_report_penalty_weight=float(raw.get("null_report_penalty_weight", 0.25)),
        activity_underuse_anneal_end_epoch=int(raw.get("activity_underuse_anneal_end_epoch", 50)),
        threshold_search_candidate_count=int(raw.get("threshold_search_candidate_count", 25)),
        threshold_calibration_geometry_weight=float(raw.get("threshold_calibration_geometry_weight", 0.1)),
        selection_activity_target_weight=float(raw.get("selection_activity_target_weight", 0.0)),
        lambda0_activity_target_weight_override=(
            None
            if raw.get("lambda0_activity_target_weight_override") is None
            else float(raw["lambda0_activity_target_weight_override"])
        ),
        selection_full_budget_activity_cap_weight=float(
            raw.get(
                "selection_full_budget_activity_cap_weight",
                raw.get("selection_budget_violation_weight", 1.0),
            )
        ),
        lambda0_full_budget_activity_slack_override=(
            None
            if raw.get("lambda0_full_budget_activity_slack_override") is None
            else float(raw["lambda0_full_budget_activity_slack_override"])
        ),
        lambda0_full_budget_activity_cap_weight_override=(
            None
            if raw.get("lambda0_full_budget_activity_cap_weight_override") is None
            else float(raw["lambda0_full_budget_activity_cap_weight_override"])
        ),
        lambda0_full_budget_activity_floor_slack_override=(
            None
            if raw.get("lambda0_full_budget_activity_floor_slack_override") is None
            else float(raw["lambda0_full_budget_activity_floor_slack_override"])
        ),
        lambda0_full_budget_activity_floor_weight_override=(
            None
            if raw.get("lambda0_full_budget_activity_floor_weight_override") is None
            else float(raw["lambda0_full_budget_activity_floor_weight_override"])
        ),
        selection_max_null_report_probability=float(raw.get("selection_max_null_report_probability", 0.05)),
        selection_null_report_weight=float(raw.get("selection_null_report_weight", 2.0)),
        sparse_warm_start_from_dense=bool(raw.get("sparse_warm_start_from_dense", True)),
        sparse_trigger_warmup_epochs=int(raw.get("sparse_trigger_warmup_epochs", 5)),
        sparse_encoder_unfreeze_epoch=sparse_encoder_unfreeze_epoch,
        sparse_early_stopping_start_epoch=sparse_early_stopping_start_epoch,
        sparse_early_stopping_patience=sparse_early_stopping_patience,
        selection_geometry_weight=float(raw.get("selection_geometry_weight", 0.1)),
        chart_selection_localization_weight=float(raw.get("chart_selection_localization_weight", 0.05)),
        chart_selection_budget_gap_weight=float(raw.get("chart_selection_budget_gap_weight", 0.25)),
        sparse_scheduler_chart_weight=float(raw.get("sparse_scheduler_chart_weight", 0.25)),
        early_stopping_patience=sparse_early_stopping_patience,
        device=str(raw.get("device", "cuda")),
        num_workers=int(raw.get("num_workers", 0)),
    )

def _load_evaluation_config(raw: dict) -> EvaluationConfig:
    """Build `EvaluationConfig` with defaults for missing keys."""

    return EvaluationConfig(
        trustworthiness_neighbors=[
            int(value) for value in raw.get("trustworthiness_neighbors", [5, 10, 20])
        ],
        continuity_neighbors=[
            int(value) for value in raw.get("continuity_neighbors", [5, 10, 20])
        ],
        spatial_grid_size=int(raw.get("spatial_grid_size", 40)),
        activity_band_lower_margin=float(raw.get("activity_band_lower_margin", 0.5)),
        activity_band_upper_margin=float(raw.get("activity_band_upper_margin", 0.25)),
        save_per_sample_outputs=bool(raw.get("save_per_sample_outputs", True)),
    )

def _load_tracking_config(raw: dict) -> TrackingConfig:
    """Build `TrackingConfig` with defaults for missing keys."""

    return TrackingConfig(
        enable_local=bool(raw.get("enable_local", True)),
        enable_wandb=bool(raw.get("enable_wandb", False)),
        wandb_project=str(raw.get("wandb_project", "etdi-dichasus")),
        wandb_entity=raw.get("wandb_entity"),
        wandb_mode=str(raw.get("wandb_mode", "online")),
        eval_every_epochs=int(raw.get("eval_every_epochs", 1)),
        evaluate_train_split=bool(raw.get("evaluate_train_split", False)),
        evaluate_test_split=bool(raw.get("evaluate_test_split", False)),
    )

def _load_artifact_config(raw: dict | None) -> ArtifactConfig | None:
    """Build `ArtifactConfig` when artifact outputs are configured."""

    if raw is None:
        return None
    base_runs_dir = _to_path(raw["runs_dir"])

    return ArtifactConfig(
        runs_dir=_apply_execution_tag(base_runs_dir),
        artifacts_dir=_apply_execution_tag(_to_path(raw["artifacts_dir"])),
        shared_cache_dir=base_runs_dir / "_cache",
        dpi=int(raw.get("dpi", 600)),
    )

def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load the full experiment configuration from a TOML file."""

    config_path = _to_path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    experiment_raw = raw.get("experiment", {})
    method_preset = experiment_raw.get("method_preset")
    preset_methods = METHOD_PRESETS.get(method_preset, []) if method_preset is not None else []
    methods = list(experiment_raw.get("methods", raw.get("methods", []))) or list(preset_methods)
    seeds = [int(value) for value in experiment_raw.get("seeds", raw.get("seeds", [7]))]

    return ExperimentConfig(
        dataset=_load_dataset_config(raw["dataset"]),
        model=_load_model_config(raw.get("model", {})),
        training=_load_training_config(raw.get("training", {})),
        evaluation=_load_evaluation_config(raw.get("evaluation", {})),
        tracking=_load_tracking_config(raw.get("tracking", {})),
        artifacts=_load_artifact_config(raw.get("artifacts")),
        methods=methods or list(DEFAULT_METHODS),
        seeds=seeds,
    )