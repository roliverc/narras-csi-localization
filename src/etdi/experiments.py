"""End-to-end training, calibration, evaluation, and export for ETDI methods."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import itertools
import math
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from etdi.config import ExperimentConfig, KNOWN_METHODS
from etdi.data.dataset import (
    PreparedDichasusDataset,
    TrajectoryWindowBatchSampler,
    collate_trajectory_batch,
)
from etdi.losses import (
    activity_band_penalty,
    channel_chart_contrastive_loss,
    localization_mse_loss,
    masked_feature_mse_loss,
    null_report_penalty,
)
from etdi.metrics import (
    conditional_null_report_errors,
    continuity,
    kruskal_stress,
    parameter_count,
    spatial_grid_statistics,
    summarize_activity,
    summarize_localization,
    trustworthiness,
)
from etdi.models import EdgeTriggeredLocalizationSystem
from etdi.models import EMADriftTrigger, RecurrentNoveltyTrigger, StatelessTrigger
from etdi.models.pca import LinearProjectionLocalizationSystem, PCAProjector, fit_pca_projection
from etdi.tracking import MetricTracker
from etdi.utils import ensure_dir, get_tqdm, save_json, set_random_seed

NUM_ARRAYS = 4
ETDI_V1_METHODS = frozenset({"etdi_stateless", "etdi_ema", "etdi_rnt"})
SPARSE_BUDGET_METHODS = frozenset({"localization_only", *ETDI_V1_METHODS})
BUDGETED_BASELINE_METHODS = frozenset(
    {
        "uniform_random",
        "received_power",
        "latent_drift",
        "linear_projection_drift",
    }
)
BUDGETED_METHODS = frozenset(
    {
        *BUDGETED_BASELINE_METHODS,
        *SPARSE_BUDGET_METHODS,
    }
)
NON_CHARTING_BASELINE_LAMBDA_CC = 0.0
STRICT_BUDGET_SPARSE_METHODS = frozenset({"etdi_stateless", "etdi_ema"})
POST_UNFREEZE_CHECKPOINT_SELECTION_SPARSE_METHODS = frozenset({"etdi_stateless", "etdi_ema"})
STRICT_BUDGET_BASELINE_METHODS = BUDGETED_BASELINE_METHODS
STRICT_BUDGET_ACTIVITY_TARGET_WEIGHT = 5.0
EMA_SUB_BUDGET_ACTIVITY_MARGIN = 0.25
EMA_FULL_BUDGET_ACTIVITY_FLOOR_SLACK = 0.4
EMA_FULL_BUDGET_ACTIVITY_CAP_SLACK = 0.1
BASELINE_THRESHOLD_REFINEMENT_CANDIDATES = 17
_DENSE_WARM_START_LOCK_POLL_SECONDS = 5.0
_DENSE_WARM_START_LOCK_STALE_SECONDS = 6 * 60 * 60
_DENSE_SIGNATURE_TRAINING_KEYS = (
    "batch_size",
    "sequence_length",
    "train_window_stride",
    "dense_epochs",
    "dense_early_stopping_patience",
    "learning_rate",
    "dense_scheduler_factor",
    "dense_scheduler_patience",
    "dense_scheduler_min_lr",
    "weight_decay",
    "clip_grad_norm",
    "lambda_cc",
    "tau",
    "sigma_cc",
    "unlabeled_auxiliary_batch_ratio",
    "unlabeled_auxiliary_chart_weight",
)
_LINEAR_PROJECTION_SIGNATURE_TRAINING_KEYS = (
    *_DENSE_SIGNATURE_TRAINING_KEYS,
    "pca_max_samples",
)
_ETDI_DISPLAY_NAMES = {
    "localization_only": "LO",
    "etdi_stateless": "ETDI-Stateless",
    "etdi_ema": "ETDI-EMA",
    "etdi_rnt": "ETDI-RNT",
}

@dataclass(slots=True)
class SparseCheckpoint:
    """One sparse ETDI checkpoint selected for a specific downstream objective."""

    state_dict: dict[str, Tensor]
    threshold: float
    epoch: int

    # Selection metrics
    selection_error: float
    selection_gap: float
    selection_activity: float

    # Constraint diagnostics
    selection_activity_cap_violation: float
    selection_activity_floor_violation: float
    selection_null_probability: float
    selection_null_violation: float

    # Geometry diagnostics
    geometry_score: float
    avg_trustworthiness: float
    avg_continuity: float
    kruskal_stress: float

    # Selection objectives
    localization_score: float
    chart_score: float

@dataclass(slots=True)
class SparseTrainingResult:
    """Container for the sparse ETDI checkpoints kept for localization and geometry."""

    localization: SparseCheckpoint
    chart: SparseCheckpoint

@dataclass(slots=True)
class ThresholdCalibrationDecision:
    """One ETDI threshold evaluation step with optional recalibration metadata."""

    payload: dict[str, Any]
    recalibrated: bool
    reason: str
    epochs_since_recalibration: int
    searched_candidates: int

@dataclass(slots=True)
class SparseMethodSettings:
    """Per-method sparse ETDI settings derived from the method name."""

    trigger_name: str
    lambda_cc: float
    chart_representation: str

def _to_cpu_payload(value: Any) -> Any:
    """Move tensors nested in a Python payload onto CPU for portable checkpointing."""

    if isinstance(value, Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _to_cpu_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_to_cpu_payload(item) for item in value]
    return value

def _jsonable_payload(value: Any) -> Any:
    """Convert nested config payloads to a stable JSON-serializable structure."""

    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): _jsonable_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable_payload(item) for item in value]
    return value

def _utc_now_iso() -> str:
    """Return one UTC timestamp in ISO-8601 format."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

def _runtime_metadata(started_at_utc: str, runtime_seconds: float, **extra: Any) -> dict[str, Any]:
    """Build one portable runtime payload for summaries and tracking metadata."""

    runtime_seconds = float(max(runtime_seconds, 0.0))
    return {
        "runtime_started_at_utc": started_at_utc,
        "runtime_finished_at_utc": _utc_now_iso(),
        "runtime_seconds": runtime_seconds,
        "runtime_minutes": runtime_seconds / 60.0,
        "runtime_hours": runtime_seconds / 3600.0,
        **extra,
    }

def _append_jsonl_row(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON object to a local JSONL artifact."""

    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable_payload(row), sort_keys=True) + "\n")

def _threshold_search_logger(
    output_dir: Path,
    *,
    method: str,
    seed: int,
    budget: int,
    selection_split: str,
) -> Callable[[dict[str, Any]], None]:
    """Build one JSONL sink for per-candidate threshold-search progress."""

    log_path = output_dir / "threshold_search.jsonl"
    budget_display_name = _budget_display_name(budget)

    def _log(row: dict[str, Any]) -> None:
        _append_jsonl_row(
            log_path,
            {
                "method": method,
                "seed": seed,
                "budget": budget,
                "budget_display_name": budget_display_name,
                "selection_split": selection_split,
                **row,
            },
        )

    return _log

def _update_tracking_metadata(output_dir: Path, extra: dict[str, Any]) -> None:
    """Merge additional metadata into one run's tracking_meta.json when present."""

    tracking_meta_path = output_dir / "tracking_meta.json"
    payload: dict[str, Any] = {}
    if tracking_meta_path.exists():
        try:
            with tracking_meta_path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                payload.update(loaded)
        except Exception:
            payload = {}
    payload.update(extra)
    save_json(tracking_meta_path, payload)

def _base_sparse_method_name(method: str) -> str:
    """Return the canonical sparse ETDI method name."""

    return method

def _base_baseline_method_name(method: str) -> str:
    """Return the canonical baseline method name."""

    return method

def _dense_warm_start_cache_family_for_method(method: str) -> str:
    """Return the dense-cache namespace used by one method."""

    del method
    return "dense_warm_start"

############################# BUDGET ENFORCEMENT HELPERS ###########################

def _strict_sparse_budget_enforcement(method: str, target_budget: int) -> bool:
    """Return whether one sparse method should use strict checkpoint budget enforcement."""

    return method in STRICT_BUDGET_SPARSE_METHODS and int(target_budget) >= NUM_ARRAYS

def _budget_band_sparse_enforcement(method: str, target_budget: int) -> bool:
    """Return whether one sparse method should treat its activity band as hard."""

    del target_budget
    return _base_sparse_method_name(method) == "etdi_ema"

def _ema_activity_band_bounds(target_budget: int | float) -> tuple[float, float]:
    """Return the tighter EMA-only selection band requested for sparse budgets."""

    target_budget = float(target_budget)
    if target_budget >= float(NUM_ARRAYS):
        return (
            max(0.0, target_budget - EMA_FULL_BUDGET_ACTIVITY_FLOOR_SLACK),
            max(0.0, target_budget - EMA_FULL_BUDGET_ACTIVITY_CAP_SLACK),
        )
    margin = float(EMA_SUB_BUDGET_ACTIVITY_MARGIN)
    return max(0.0, target_budget - margin), target_budget + margin

def _method_activity_band_bounds(
    method: str,
    config: ExperimentConfig,
    target_budget: int | float,
) -> tuple[float, float]:
    """Return the active selection band for one sparse method and budget."""

    if _base_sparse_method_name(method) == "etdi_ema":
        return _ema_activity_band_bounds(target_budget)
    return _activity_band_bounds(config, target_budget)

def _method_training_activity_band_settings(
    method: str,
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> tuple[float, float, float | None]:
    """Return training-time activity-band settings for one sparse method."""

    if _base_sparse_method_name(method) == "etdi_ema":
        lower_bound, upper_bound = _ema_activity_band_bounds(target_budget)
        return (
            max(0.0, float(target_budget) - lower_bound),
            float(upper_bound) - float(target_budget),
            float(upper_bound) if int(target_budget) >= NUM_ARRAYS else None,
        )
    return (
        float(config.training.activity_band_lower_margin),
        float(config.training.activity_band_upper_margin),
        _sparse_full_budget_mean_activity_upper_bound(target_budget, config, lambda_cc),
    )

def _post_unfreeze_sparse_checkpoint_selection(method: str) -> bool:
    """Return whether one sparse method may only select checkpoints after encoder unfreeze."""

    return _base_sparse_method_name(method) in POST_UNFREEZE_CHECKPOINT_SELECTION_SPARSE_METHODS

def _sparse_checkpoint_selection_eligible(
    *,
    checkpoint_selection_requires_unfrozen_encoder: bool,
    encoder_trainable: bool,
) -> bool:
    """Return whether the current sparse checkpoint is eligible to become the saved best."""

    return (not checkpoint_selection_requires_unfrozen_encoder) or bool(encoder_trainable)

def _serialize_artifact_export_for_method(method: str) -> bool:
    """Return whether one method should serialize its heavy end-of-run artifact export."""

    return _base_sparse_method_name(method) != "etdi_rnt"

def _threshold_calibration_name(method: str, config: ExperimentConfig) -> str:
    """Return the threshold-calibration label used by these experiments."""

    del method, config
    return "cal-every-epoch"

def _method_display_name(method: str, config: ExperimentConfig) -> str:
    """Build one display label that includes ETDI training and calibration variants."""

    if method == "localization_only":
        return _ETDI_DISPLAY_NAMES[method]
    base_method = _base_sparse_method_name(method)
    base_label = _ETDI_DISPLAY_NAMES.get(base_method, base_method)
    if base_method in _ETDI_DISPLAY_NAMES:
        return f"{base_label} [{_threshold_calibration_name(method, config)}]"
    return base_label

############################# MODEL SIGNATURES ###########################

def _dense_signature_training_payload(
    config: ExperimentConfig,
    lambda_cc: float,
    keys: tuple[str, ...],
) -> dict[str, Any]:
    """Return dense-training settings that affect a reusable backbone."""

    return {
        key: _jsonable_payload(lambda_cc if key == "lambda_cc" else getattr(config.training, key))
        for key in keys
    }

def _dense_warm_start_signature(config: ExperimentConfig, lambda_cc: float) -> str:
    """Return a config signature for one reusable dense warm-start family."""

    payload = {
        "dataset": asdict(config.dataset),
        "model": asdict(config.model),
        "training": _dense_signature_training_payload(
            config,
            lambda_cc,
            _DENSE_SIGNATURE_TRAINING_KEYS,
        ),
        "tracking": {
            "eval_every_epochs": config.tracking.eval_every_epochs,
        },
        "lambda_cc": lambda_cc,
    }
    encoded = json.dumps(_jsonable_payload(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]

def _linear_projection_warm_start_signature(config: ExperimentConfig, lambda_cc: float) -> str:
    """Return a config signature for one reusable LP+DT dense backbone."""

    payload = {
        "dataset": asdict(config.dataset),
        "model": {
            "encoder_latent_dim": config.model.encoder.latent_dim,
            "fusion": asdict(config.model.fusion),
            "chart_dim": config.model.chart_dim,
            "localization_dim": config.model.localization_dim,
        },
        "training": _dense_signature_training_payload(
            config,
            lambda_cc,
            _LINEAR_PROJECTION_SIGNATURE_TRAINING_KEYS,
        ),
        "tracking": {
            "eval_every_epochs": config.tracking.eval_every_epochs,
        },
        "lambda_cc": lambda_cc,
    }
    encoded = json.dumps(_jsonable_payload(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(encoded).hexdigest()[:12]

############################# SAFE ATOMIC OPERATIONS HELPERS ###########################

def _atomic_torch_save(payload: Any, path: Path) -> None:
    """Persist one Torch payload atomically."""

    ensure_dir(path.parent)
    temporary_path = path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)

############################# MODEL TRAINING AND RESTART HELPERS ###########################

def _training_state_path(output_dir: Path) -> Path:
    """Return the resumable training-state checkpoint path for one run directory."""

    return output_dir / "training_state.pt"

def _load_training_state(path: Path) -> dict[str, Any] | None:
    """Load one resumable training-state payload when it exists and is readable."""

    if not path.exists():
        return None
    try:
        payload = torch.load(path, map_location="cpu")
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None

def _move_optimizer_state_to_device(optimizer: Adam, device: torch.device) -> None:
    """Move optimizer state tensors onto the target device after loading a checkpoint."""

    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, Tensor):
                state[key] = value.to(device)

def _load_resume_state(output_dir: Path | None, expected_kind: str, resume_requested: bool) -> dict[str, Any] | None:
    """Return resumable state for one output directory or raise when an old run is not resumable."""

    if not resume_requested or output_dir is None:
        return None
    state_path = _training_state_path(output_dir)
    payload = _load_training_state(state_path)
    if payload is not None:
        if payload.get("kind") != expected_kind:
            raise RuntimeError(
                f"Resume state at {state_path} has kind {payload.get('kind')!r}, expected {expected_kind!r}."
            )
        return payload
    legacy_markers = [
        output_dir / "history.jsonl",
        output_dir / "history.csv",
        output_dir / "tracking_meta.json",
    ]
    if any(path.exists() for path in legacy_markers):
        raise RuntimeError(
            f"Cannot resume run at {output_dir}: no resumable training_state.pt found. "
            "This run likely predates resumable checkpoints."
        )
    return None

def _serialize_sparse_checkpoint(checkpoint: SparseCheckpoint) -> dict[str, Any]:
    """Convert one in-memory sparse checkpoint into a serializable payload."""

    return {
        "state_dict": _to_cpu_payload(checkpoint.state_dict),
        "threshold": checkpoint.threshold,
        "epoch": checkpoint.epoch,
        "selection_error": checkpoint.selection_error,
        "selection_gap": checkpoint.selection_gap,
        "selection_activity": checkpoint.selection_activity,
        "selection_activity_cap_violation": checkpoint.selection_activity_cap_violation,
        "selection_activity_floor_violation": checkpoint.selection_activity_floor_violation,
        "selection_null_probability": checkpoint.selection_null_probability,
        "selection_null_violation": checkpoint.selection_null_violation,
        "geometry_score": checkpoint.geometry_score,
        "avg_trustworthiness": checkpoint.avg_trustworthiness,
        "avg_continuity": checkpoint.avg_continuity,
        "kruskal_stress": checkpoint.kruskal_stress,
        "localization_score": checkpoint.localization_score,
        "chart_score": checkpoint.chart_score,
    }

def _deserialize_sparse_checkpoint(payload: dict[str, Any]) -> SparseCheckpoint:
    """Restore one sparse checkpoint from its serialized payload."""

    return SparseCheckpoint(
        state_dict=payload["state_dict"],
        threshold=float(payload["threshold"]),
        epoch=int(payload["epoch"]),
        selection_error=float(payload["selection_error"]),
        selection_gap=float(payload["selection_gap"]),
        selection_activity=float(payload["selection_activity"]),
        selection_activity_cap_violation=float(payload.get("selection_activity_cap_violation", 0.0)),
        selection_activity_floor_violation=float(payload.get("selection_activity_floor_violation", 0.0)),
        selection_null_probability=float(payload["selection_null_probability"]),
        selection_null_violation=float(payload["selection_null_violation"]),
        geometry_score=float(payload["geometry_score"]),
        avg_trustworthiness=float(payload["avg_trustworthiness"]),
        avg_continuity=float(payload["avg_continuity"]),
        kruskal_stress=float(payload["kruskal_stress"]),
        localization_score=float(payload["localization_score"]),
        chart_score=float(payload["chart_score"]),
    )

def _parse_run_spec(spec: str) -> tuple[str, int | None]:
    """Parse a run spec in the form `method` or `method@budget`."""

    raw = spec.strip()
    if not raw:
        raise ValueError("Run specs must not be empty.")
    if "@" not in raw:
        return raw, None
    method, budget_text = raw.split("@", maxsplit=1)
    method = method.strip()
    budget_text = budget_text.strip()
    if not method or not budget_text:
        raise ValueError(f"Invalid run spec {spec!r}. Expected 'method' or 'method@budget'.")
    return method, int(budget_text)

def _sparse_method_settings(method: str, config: ExperimentConfig) -> SparseMethodSettings:
    """Map one sparse method name to trigger/training settings."""

    trigger_name = {
        "localization_only": "rnt",
        "etdi_stateless": "stateless",
        "etdi_ema": "ema",
        "etdi_rnt": "rnt",
    }.get(method)
    if trigger_name is None:
        raise KeyError(f"Unsupported sparse method {method}.")
    return SparseMethodSettings(
        trigger_name=trigger_name,
        lambda_cc=0.0 if method == "localization_only" else config.training.lambda_cc,
        chart_representation=_chart_representation_for_method(method),
    )

def _dense_warm_start_checkpoint_path(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    cache_family: str = "dense_warm_start",
) -> Path:
    """Return the cache path for a reusable dense warm-start checkpoint."""

    if config.artifacts is None:
        raise RuntimeError("Artifact paths must be set in the experiment config.")
    lambda_tag = str(lambda_cc).replace(".", "p")
    signature = _dense_warm_start_signature(config, lambda_cc)
    return (
        config.artifacts.shared_cache_dir
        / cache_family
        / f"sig={signature}"
        / f"seed={seed}"
        / f"lambda_cc={lambda_tag}"
        / "model.pt"
    )

def _dense_warm_start_cache_dir(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    cache_family: str = "dense_warm_start",
) -> Path:
    """Return the cache directory that stores one reusable dense warm-start run."""

    return _dense_warm_start_checkpoint_path(config, seed, lambda_cc, cache_family=cache_family).parent

def _linear_projection_warm_start_checkpoint_path(config: ExperimentConfig, seed: int, lambda_cc: float) -> Path:
    """Return the cache path for a reusable LP+DT dense backbone."""

    if config.artifacts is None:
        raise RuntimeError("Artifact paths must be set in the experiment config.")
    lambda_tag = str(lambda_cc).replace(".", "p")
    signature = _linear_projection_warm_start_signature(config, lambda_cc)
    return (
        config.artifacts.shared_cache_dir
        / "linear_projection_warm_start"
        / f"sig={signature}"
        / f"seed={seed}"
        / f"lambda_cc={lambda_tag}"
        / "model.pt"
    )

def _linear_projection_warm_start_cache_dir(config: ExperimentConfig, seed: int, lambda_cc: float) -> Path:
    """Return the cache directory that stores one shared LP+DT dense backbone run."""

    return _linear_projection_warm_start_checkpoint_path(config, seed, lambda_cc).parent

def _dense_warm_start_lock_path(checkpoint_path: Path) -> Path:
    """Return the inter-process lock path for one dense warm-start checkpoint."""

    return checkpoint_path.with_suffix(".lock")

def _artifact_export_lock_path(config: ExperimentConfig, seed: int) -> Path:
    """Return the shared lock path used to serialize heavy end-of-run artifact exports."""

    if config.artifacts is None:
        raise RuntimeError("Artifact paths must be set in the experiment config.")
    return config.artifacts.runs_dir / f".seed={seed}.artifact_export.lock"

############################# SAFE ATOMIC OPERATIONS HELPERS  ###########################

def _try_acquire_file_lock(lock_path: Path, stale_seconds: float) -> bool:
    """Claim a filesystem lock when it is free or stale."""

    ensure_dir(lock_path.parent)
    now = time.time()
    for attempt in range(2):
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if attempt == 1:
                return False
            try:
                age_seconds = now - lock_path.stat().st_mtime
            except FileNotFoundError:
                continue
            if age_seconds <= stale_seconds:
                return False
            try:
                lock_path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                return False
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "time": now}, handle)
        return True
    return False

def _release_file_lock(lock_path: Path) -> None:
    """Release a filesystem lock if it exists."""

    try:
        lock_path.unlink()
    except FileNotFoundError:
        pass

def _run_with_artifact_export_lock(
    config: ExperimentConfig,
    *,
    seed: int,
    method: str,
    action: Callable[[], None],
) -> None:
    """Serialize heavy post-training exports for methods that should not export in parallel."""

    if not _serialize_artifact_export_for_method(method):
        action()
        return
    lock_path = _artifact_export_lock_path(config, seed)
    while True:
        if _try_acquire_file_lock(lock_path, stale_seconds=_DENSE_WARM_START_LOCK_STALE_SECONDS):
            try:
                action()
                return
            finally:
                _release_file_lock(lock_path)
        time.sleep(_DENSE_WARM_START_LOCK_POLL_SECONDS)

def _try_acquire_dense_warm_start_lock(checkpoint_path: Path) -> bool:
    """Claim the dense warm-start training lock when it is free or stale."""

    return _try_acquire_file_lock(
        _dense_warm_start_lock_path(checkpoint_path),
        stale_seconds=_DENSE_WARM_START_LOCK_STALE_SECONDS,
    )

def _release_dense_warm_start_lock(checkpoint_path: Path) -> None:
    """Release the dense warm-start training lock if this worker owns it."""

    _release_file_lock(_dense_warm_start_lock_path(checkpoint_path))

############################ CHECKPOINT HANDLING HELPERS ###########################

def _wait_for_dense_warm_start_checkpoint(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    device: torch.device,
    cache_family: str = "dense_warm_start",
) -> EdgeTriggeredLocalizationSystem | None:
    """Poll until another worker finishes writing one dense warm-start checkpoint."""

    checkpoint_path = _dense_warm_start_checkpoint_path(config, seed, lambda_cc, cache_family=cache_family)
    while True:
        cached = _load_dense_warm_start_checkpoint(config, seed, lambda_cc, device, cache_family=cache_family)
        if cached is not None:
            return cached
        lock_path = _dense_warm_start_lock_path(checkpoint_path)
        if not lock_path.exists():
            return None
        try:
            age_seconds = time.time() - lock_path.stat().st_mtime
        except FileNotFoundError:
            return None
        if age_seconds > _DENSE_WARM_START_LOCK_STALE_SECONDS:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass
            return None
        time.sleep(_DENSE_WARM_START_LOCK_POLL_SECONDS)

def _wait_for_linear_projection_warm_start_checkpoint(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    device: torch.device,
) -> LinearProjectionLocalizationSystem | None:
    """Poll until another worker finishes writing the shared LP+DT checkpoint."""

    checkpoint_path = _linear_projection_warm_start_checkpoint_path(config, seed, lambda_cc)
    while True:
        cached = _load_linear_projection_warm_start_checkpoint(config, seed, lambda_cc, device)
        if cached is not None:
            return cached
        lock_path = _dense_warm_start_lock_path(checkpoint_path)
        if not lock_path.exists():
            return None
        try:
            age_seconds = time.time() - lock_path.stat().st_mtime
        except FileNotFoundError:
            return None
        if age_seconds > _DENSE_WARM_START_LOCK_STALE_SECONDS:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                pass
            return None
        time.sleep(_DENSE_WARM_START_LOCK_POLL_SECONDS)

def _save_model_checkpoint(model: nn.Module, checkpoint_path: Path) -> None:
    """Persist a lightweight CPU checkpoint atomically."""

    payload = {
        "model_state": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        }
    }
    _atomic_torch_save(payload, checkpoint_path)

def _save_linear_projection_warm_start_checkpoint(
    model: LinearProjectionLocalizationSystem,
    checkpoint_path: Path,
) -> None:
    """Persist a lightweight CPU checkpoint for one LP+DT dense backbone."""

    payload = {
        "projector_mean": model.projector.mean.detach().cpu(),
        "projector_components": model.projector.components.detach().cpu(),
        "model_state": {
            name: tensor.detach().cpu()
            for name, tensor in model.state_dict().items()
        },
    }
    _atomic_torch_save(payload, checkpoint_path)

def _load_dense_warm_start_checkpoint(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    device: torch.device,
    cache_family: str = "dense_warm_start",
) -> EdgeTriggeredLocalizationSystem | None:
    """Load a cached dense warm-start checkpoint when it is available."""

    checkpoint_path = _dense_warm_start_checkpoint_path(config, seed, lambda_cc, cache_family=cache_family)
    if not checkpoint_path.exists():
        return None
    model = EdgeTriggeredLocalizationSystem(config.model, num_arrays=NUM_ARRAYS, trigger_name=None).to(device)
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
    except Exception:
        return None
    return model

def _load_linear_projection_warm_start_checkpoint(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    device: torch.device,
) -> LinearProjectionLocalizationSystem | None:
    """Load a cached LP+DT dense backbone checkpoint when available."""

    checkpoint_path = _linear_projection_warm_start_checkpoint_path(config, seed, lambda_cc)
    if not checkpoint_path.exists():
        return None
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        mean = checkpoint["projector_mean"].detach().cpu().numpy()
        components = checkpoint["projector_components"].detach().cpu().numpy()
        model = LinearProjectionLocalizationSystem(
            projector=PCAProjector(mean=mean, components=components),
            fusion_config=config.model.fusion,
            num_arrays=NUM_ARRAYS,
            output_dim=config.model.localization_dim,
            chart_dim=config.model.chart_dim,
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
    except Exception:
        return None
    return model

def _maybe_save_dense_warm_start_checkpoint(
    config: ExperimentConfig,
    seed: int,
    lambda_cc: float,
    model: nn.Module,
    cache_family: str = "dense_warm_start",
) -> None:
    """Cache a trained dense model for later sparse warm-starting."""

    checkpoint_path = _dense_warm_start_checkpoint_path(config, seed, lambda_cc, cache_family=cache_family)
    if checkpoint_path.exists():
        return
    _save_model_checkpoint(model, checkpoint_path)

def _dense_helper_output_lock_path(output_dir: Path) -> Path:
    """Return the lock path used when materializing one `budget=dense` helper run."""

    return output_dir.with_name(f"{output_dir.name}.lock")

############################# TRAINING ARTIFACTS HELPERS ###########################

def _dense_helper_history_available(source_dir: Path | None) -> bool:
    """Return whether a source directory contains reusable dense training history."""

    if source_dir is None:
        return False
    return (source_dir / "history.jsonl").exists()

def _dense_helper_run_complete(output_dir: Path, selection_split: str, require_history: bool) -> bool:
    """Check whether a helper dense directory already contains the expected artifacts."""

    required = [
        output_dir / "tracking_meta.json",
        output_dir / f"{selection_split}_metrics.json",
        output_dir / "test_metrics.json",
        output_dir / "summary.json",
    ]
    if require_history:
        required.append(output_dir / "history.jsonl")
    return all(path.exists() for path in required)

def _copy_dense_helper_history(source_dir: Path | None, output_dir: Path) -> None:
    """Copy reusable dense training histories into one helper dense directory."""

    if source_dir is None:
        return
    for file_name in ("history.jsonl", "history.csv"):
        source_path = source_dir / file_name
        destination_path = output_dir / file_name
        if not source_path.exists() or source_path == destination_path:
            continue
        shutil.copyfile(source_path, destination_path)

def _save_dense_helper_outputs(
    output_dir: Path,
    method: str,
    seed: int,
    lambda_cc: float,
    model: nn.Module,
    dataloaders: dict[str, DataLoader],
    config: ExperimentConfig,
    device: torch.device,
    selection_split: str,
    source_history_dir: Path | None = None,
    runtime_metadata: dict[str, Any] | None = None,
) -> None:
    """Materialize one auditable `budget=dense` helper run with metrics and history."""

    output_dir = ensure_dir(output_dir)
    lock_path = _dense_helper_output_lock_path(output_dir)
    chart_representation = _chart_representation_for_method(method)
    require_history = _dense_helper_history_available(source_history_dir)
    metadata = {
        "method": method,
        "seed": seed,
        "budget": None,
        "lambda_cc": lambda_cc,
        "helper_dense": True,
        "selection_split": selection_split,
    }
    if source_history_dir is not None:
        metadata["shared_dense_history_source"] = str(source_history_dir)
    summary_extra = {
        "lambda_cc": lambda_cc,
        "selection_split": selection_split,
        "helper_dense": True,
        "chart_representation": chart_representation,
    }
    if runtime_metadata is not None:
        summary_extra.update(runtime_metadata)
        metadata.update(runtime_metadata)

    while True:
        if _dense_helper_run_complete(output_dir, selection_split, require_history=require_history):
            return
        if _try_acquire_file_lock(lock_path, stale_seconds=_DENSE_WARM_START_LOCK_STALE_SECONDS):
            try:
                if _dense_helper_run_complete(output_dir, selection_split, require_history=require_history):
                    return
                _copy_dense_helper_history(source_history_dir, output_dir)
                save_json(output_dir / "tracking_meta.json", metadata)
                selection_payload = _evaluate_dense_model(
                    model=model,
                    loader=dataloaders[selection_split],
                    device=device,
                    target_budget=NUM_ARRAYS,
                    config=config,
                    gate_mode="dense",
                    seed=seed,
                    chart_representation=chart_representation,
                )
                test_payload = _evaluate_dense_model(
                    model=model,
                    loader=dataloaders["test"],
                    device=device,
                    target_budget=NUM_ARRAYS,
                    config=config,
                    gate_mode="dense",
                    seed=seed,
                    chart_representation=chart_representation,
                )
                _save_bundle(output_dir, selection_split, selection_payload)
                _save_bundle(output_dir, "test", test_payload)
                _save_summary(output_dir, method, seed, None, None, model, summary_extra)
                return
            finally:
                _release_file_lock(lock_path)
        time.sleep(_DENSE_WARM_START_LOCK_POLL_SECONDS)

def _initialize_sparse_from_dense(
    sparse_model: EdgeTriggeredLocalizationSystem,
    dense_model: EdgeTriggeredLocalizationSystem,
    target_budget: int,
) -> None:
    """Copy encoder/fusion weights from a dense model and set a trigger prior."""

    sparse_model.encoder.load_state_dict(deepcopy(dense_model.encoder.state_dict()))
    sparse_model.fusion.load_state_dict(deepcopy(dense_model.fusion.state_dict()))
    if sparse_model.trigger is None:
        return

    report_probability = float(np.clip(target_budget / NUM_ARRAYS, 1e-4, 1.0 - 1e-4))
    report_logit = float(np.log(report_probability / (1.0 - report_probability)))
    linear_layers = [module for module in sparse_model.trigger.network.modules() if isinstance(module, nn.Linear)]
    if linear_layers and linear_layers[-1].bias is not None:
        linear_layers[-1].bias.data.fill_(report_logit)

def _set_sparse_encoder_trainable(model: EdgeTriggeredLocalizationSystem, trainable: bool) -> None:
    """Enable or freeze encoder updates during sparse ETDI training."""

    for parameter in model.encoder.parameters():
        parameter.requires_grad = trainable

def _set_sparse_fusion_trainable(model: EdgeTriggeredLocalizationSystem, trainable: bool) -> None:
    """Enable or freeze fusion updates during sparse ETDI training."""

    for parameter in model.fusion.parameters():
        parameter.requires_grad = trainable

def _freeze_module(module: nn.Module) -> None:
    """Disable gradients on a module used only as a teacher or evaluator."""

    for parameter in module.parameters():
        parameter.requires_grad = False

def _build_sparse_optimizer(model: EdgeTriggeredLocalizationSystem, config: ExperimentConfig) -> Adam:
    """Build sparse-stage optimizer groups with a lower LR for fusion finetuning."""

    parameter_groups = []
    if model.trigger is not None:
        trigger_parameters = [parameter for parameter in model.trigger.parameters() if parameter.requires_grad]
        if trigger_parameters:
            parameter_groups.append(
                {
                    "name": "trigger",
                    "params": trigger_parameters,
                    "lr": config.training.sparse_trigger_learning_rate,
                }
            )
    fusion_parameters = [parameter for parameter in model.fusion.parameters() if parameter.requires_grad]
    if fusion_parameters:
        parameter_groups.append(
            {
                "name": "fusion",
                "params": fusion_parameters,
                "lr": config.training.sparse_fusion_learning_rate,
            }
        )
    encoder_parameters = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    if encoder_parameters:
        parameter_groups.append(
            {
                "name": "encoder",
                "params": encoder_parameters,
                "lr": config.training.sparse_encoder_learning_rate,
            }
        )
    if not parameter_groups:
        raise ValueError("Sparse ETDI optimizer has no trainable parameters.")
    return Adam(parameter_groups, weight_decay=config.training.weight_decay)

def _build_sparse_scheduler(optimizer: Adam, config: ExperimentConfig) -> ReduceLROnPlateau:
    """Build the sparse-stage validation scheduler."""

    return ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.training.sparse_scheduler_factor,
        patience=config.training.sparse_scheduler_patience,
        min_lr=config.training.sparse_scheduler_min_lr,
    )

def _optimizer_learning_rates(optimizer: Adam) -> dict[str, float]:
    """Expose current optimizer group learning rates for metric logging."""

    learning_rates = {}
    for index, group in enumerate(optimizer.param_groups):
        name = group.get("name", f"group_{index}")
        learning_rates[f"train_{name}_learning_rate"] = float(group["lr"])
    return learning_rates

def _target_positions(batch: dict[str, Any], localization_dim: int) -> Tensor:
    """Slice localization targets to the configured output dimensionality."""

    return batch["positions"][..., :localization_dim]

def _chart_targets(batch: dict[str, Any], chart_dim: int) -> Tensor:
    """Slice channel-chart targets to the configured embedding dimensionality."""

    return batch["positions"][..., :chart_dim]

def _chart_representation_for_method(method: str) -> str:
    """Choose the representation used for geometry evaluation for one method."""

    return "pooled" if method == "localization_only" else "head"

def _geometry_representation_dim(config: ExperimentConfig, chart_representation: str) -> int:
    """Return the embedding width associated with one geometry representation."""

    if chart_representation == "pooled_full":
        return int(config.model.fusion.pooled_dim)
    return int(config.model.chart_dim)

def _dense_teacher_distillation_losses(
    student_outputs: Any,
    teacher_outputs: Any,
    batch: dict[str, Any],
    config: ExperimentConfig,
    lambda_cc: float,
    weight_scale: float = 1.0,
) -> dict[str, Tensor]:
    """Compare sparse student predictions to a frozen dense teacher on valid timesteps."""

    pooled = masked_feature_mse_loss(
        student_outputs.pooled,
        teacher_outputs.pooled,
        batch["sequence_mask"],
    )

    chart_weight = (
        config.training.teacher_chart_distillation_weight
        if lambda_cc > 0.0
        else 0.0
    )
    chart = masked_feature_mse_loss(
        student_outputs.chart,
        teacher_outputs.chart,
        batch["sequence_mask"],
    )

    position = masked_feature_mse_loss(
        student_outputs.position,
        teacher_outputs.position,
        batch["sequence_mask"],
        label_mask=batch["visible_label_mask"],
    )

    total = (
        weight_scale
        * (
            config.training.teacher_pooled_distillation_weight * pooled
            + chart_weight * chart
            + config.training.teacher_position_distillation_weight * position
        )
    )
    return {
        "pooled": pooled,
        "chart": chart,
        "position": position,
        "total": total,
    }

def _underuse_weight_for_epoch(config: ExperimentConfig, epoch: int) -> float:
    """Linearly anneal the sparse underuse penalty toward zero for upper-bound budgets."""

    end_epoch = max(1, config.training.activity_underuse_anneal_end_epoch)
    if epoch >= end_epoch:
        return 0.0
    progress = max(0.0, float(epoch - 1) / float(max(1, end_epoch - 1)))
    return float(config.training.activity_underuse_weight) * (1.0 - progress)

def _uses_lambda0_full_budget_overrides(
    target_budget: int | float,
    lambda_cc: float,
) -> bool:
    """Return whether the lambda=0 full-budget anti-collapse overrides should apply."""

    return float(target_budget) >= float(NUM_ARRAYS) and math.isclose(float(lambda_cc), 0.0, abs_tol=1e-12)

def _threshold_search_candidate_count(
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> int:
    """Return the configured threshold-search grid size."""

    del target_budget, lambda_cc
    return max(2, int(config.training.threshold_search_candidate_count))

def _sparse_full_budget_mean_activity_upper_bound(
    target_budget: int | float,
    config: ExperimentConfig,
    lambda_cc: float,
) -> float | None:
    """Return the sparse full-budget mean-activity cap used to avoid dense collapse."""

    slack = float(config.training.sparse_full_budget_activity_slack)
    override = config.training.lambda0_full_budget_activity_slack_override
    if override is not None and _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
        slack = float(override)
    slack = max(0.0, slack)
    if slack <= 0.0 or float(target_budget) < float(NUM_ARRAYS):
        return None
    return max(0.0, float(target_budget) - slack)

def _sparse_full_budget_mean_activity_lower_bound(
    target_budget: int | float,
    config: ExperimentConfig,
    lambda_cc: float,
) -> float | None:
    """Return the sparse full-budget mean-activity floor used to avoid over-pruning."""

    slack = config.training.lambda0_full_budget_activity_floor_slack_override
    if slack is None or not _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
        return None
    slack = max(0.0, float(slack))
    return max(0.0, float(target_budget) - slack)

def _sparse_activity_cap_violation(
    mean_activity: float,
    target_budget: int | float,
    config: ExperimentConfig,
    lambda_cc: float,
) -> float:
    """Measure excess mean activity above the sparse full-budget cap when configured."""

    upper_bound = _sparse_full_budget_mean_activity_upper_bound(target_budget, config, lambda_cc)
    if upper_bound is None:
        return 0.0
    return max(float(mean_activity) - upper_bound, 0.0)

def _sparse_activity_floor_violation(
    mean_activity: float,
    target_budget: int | float,
    config: ExperimentConfig,
    lambda_cc: float,
) -> float:
    """Measure mean activity shortfall below the sparse full-budget floor when configured."""

    lower_bound = _sparse_full_budget_mean_activity_lower_bound(target_budget, config, lambda_cc)
    if lower_bound is None:
        return 0.0
    return max(lower_bound - float(mean_activity), 0.0)

def _activity_band_bounds(
    config: ExperimentConfig,
    target_budget: int | float,
    *,
    override: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Return the standard evaluation-time activity band for one target budget."""

    if override is not None:
        return float(override[0]), float(override[1])
    lower_bound = max(
        0.0,
        float(target_budget) - float(config.evaluation.activity_band_lower_margin),
    )
    upper_bound = float(target_budget) + float(config.evaluation.activity_band_upper_margin)
    return lower_bound, upper_bound

def _activity_band_violation(
    mean_activity: float,
    target_budget: int | float,
    config: ExperimentConfig,
    *,
    activity_band_bounds: tuple[float, float] | None = None,
) -> float:
    """Measure how far one mean activity lies outside the standard budget band."""

    mean_activity = float(mean_activity)
    if not np.isfinite(mean_activity):
        return float("inf")
    lower_bound, upper_bound = _activity_band_bounds(
        config,
        target_budget,
        override=activity_band_bounds,
    )
    if mean_activity < lower_bound:
        return lower_bound - mean_activity
    if mean_activity > upper_bound:
        return mean_activity - upper_bound
    return 0.0

def _activity_band_overuse_violation(
    mean_activity: float,
    target_budget: int | float,
    config: ExperimentConfig,
    *,
    activity_band_bounds: tuple[float, float] | None = None,
) -> float:
    """Measure how far one mean activity exceeds the standard band upper bound."""

    mean_activity = float(mean_activity)
    if not np.isfinite(mean_activity):
        return float("inf")
    _, upper_bound = _activity_band_bounds(
        config,
        target_budget,
        override=activity_band_bounds,
    )
    return max(mean_activity - upper_bound, 0.0)

def _activity_constraint_penalties(
    metrics: dict[str, Any],
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> tuple[float, float, float]:
    """Extract budget and null-report constraint violations from one metric bundle."""

    activity = metrics["activity"]
    budget_violation = float(activity["budget_gap"])
    mean_activity = float(activity["mean_activity"])
    budget_violation = max(
        budget_violation,
        _sparse_activity_cap_violation(mean_activity, target_budget, config, lambda_cc),
        _sparse_activity_floor_violation(mean_activity, target_budget, config, lambda_cc),
    )
    null_probability = float(activity["null_report_probability"])
    null_violation = max(
        null_probability - config.training.selection_max_null_report_probability,
        0.0,
    )
    return budget_violation, null_probability, null_violation

############################# THRESHOLDING HELPERS ###########################

@torch.no_grad()
def _threshold_independent_etdi_candidates(
    model: EdgeTriggeredLocalizationSystem,
    cached_batches: list[dict[str, Any]],
    device: torch.device,
    *,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
) -> np.ndarray:
    """Return one local threshold window derived from actual validation probabilities.

    For Stateless/EMA runs, the useful thresholds can live inside a tiny slice
    of [0, 1] after dense warm starts, and the original uniform ETDI grid can
    miss them entirely. Candidate thresholds are derived directly from the
    realized validation probabilities for those triggers at every budget.
    """

    trigger = getattr(model, "trigger", None)
    if not isinstance(trigger, (StatelessTrigger, EMADriftTrigger)):
        return np.linspace(
            0.0,
            1.0,
            num=_threshold_search_candidate_count(
                config,
                target_budget=target_budget,
                lambda_cc=lambda_cc,
            ),
            dtype=np.float64,
        )

    candidate_count = _threshold_search_candidate_count(
        config,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
    )
    state_cache: dict[str, dict[str, Tensor]] = {}
    collected_scores: list[np.ndarray] = []

    for cached_batch in cached_batches:
        batch = _move_batch(cached_batch, device)
        latents = batch["latents"]
        initial_trigger_state = _build_trigger_initial_state(model, batch, device, state_cache)
        probabilities, _, _, final_trigger_state = trigger(
            latents=latents,
            stochastic=False,
            threshold=None,
            initial_state=initial_trigger_state,
        )
        _update_trigger_state_cache(batch, final_trigger_state, state_cache)
        evaluation_mask = batch["evaluation_mask"].bool()
        valid_scores = probabilities[evaluation_mask].detach().cpu().numpy().reshape(-1)
        if valid_scores.size > 0:
            collected_scores.append(valid_scores)

    if not collected_scores:
        return np.linspace(0.0, 1.0, num=candidate_count, dtype=np.float64)

    scores = np.concatenate(collected_scores, axis=0)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return np.linspace(0.0, 1.0, num=candidate_count, dtype=np.float64)

    unique_scores = np.unique(np.clip(scores.astype(np.float64), 0.0, 1.0))
    if unique_scores.size <= candidate_count:
        return unique_scores

    target_activity = float(target_budget)
    full_budget_upper_bound = _sparse_full_budget_mean_activity_upper_bound(
        target_budget,
        config,
        lambda_cc,
    )
    if full_budget_upper_bound is not None:
        target_activity = min(target_activity, float(full_budget_upper_bound))
    desired_active_fraction = min(max(target_activity / float(NUM_ARRAYS), 0.0), 1.0)
    inactive_fraction = 1.0 - desired_active_fraction
    return _probability_quantile_shortlist(
        scores,
        anchor_quantile=inactive_fraction,
        max_candidates=candidate_count,
    )

def _baseline_budget_target_feasible(
    scores: dict[str, float],
    *,
    budget_violation: float,
) -> bool:
    """Return whether one baseline candidate satisfies the adapted hard budget-side checks."""

    return budget_violation <= 1e-8 and scores["selection_activity_target_deviation"] <= 1e-8

def _baseline_budget_match_tolerance(target_budget: int) -> float:
    """Return the activity tolerance used for baseline search diagnostics."""

    del target_budget
    return 0.05

def _uniform_random_budget_probability(target_budget: int) -> float:
    """Return the closed-form URR Bernoulli probability for one target budget."""

    return min(max(float(target_budget) / float(NUM_ARRAYS), 0.0), 1.0)

def _candidate_shortlist(
    candidates: np.ndarray,
    *,
    anchor: float,
    max_candidates: int = BASELINE_THRESHOLD_REFINEMENT_CANDIDATES,
) -> np.ndarray:
    """Return one local candidate window around the activity-only anchor threshold."""

    if candidates.size <= max_candidates:
        return candidates
    anchor_index = int(np.argmin(np.abs(candidates - float(anchor))))
    radius = max_candidates // 2
    start = max(0, anchor_index - radius)
    end = min(candidates.size, start + max_candidates)
    start = max(0, end - max_candidates)
    return np.asarray(candidates[start:end], dtype=np.float64)

def _probability_quantile_shortlist(
    scores: np.ndarray,
    *,
    anchor_quantile: float,
    max_candidates: int,
) -> np.ndarray:
    """Return one shortlist from a local empirical probability-quantile window."""

    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return np.linspace(0.0, 1.0, num=max_candidates, dtype=np.float64)

    anchor_quantile = float(np.clip(anchor_quantile, 0.0, 1.0))
    half_window = max(0.125, 2.0 / float(max(max_candidates, 2)))
    lower_quantile = max(0.0, anchor_quantile - half_window)
    upper_quantile = min(1.0, anchor_quantile + half_window)
    if upper_quantile <= lower_quantile + 1e-12:
        return np.asarray([float(np.quantile(scores, anchor_quantile))], dtype=np.float64)

    quantile_levels = np.linspace(
        lower_quantile,
        upper_quantile,
        num=max_candidates,
        dtype=np.float64,
    )
    return np.unique(
        np.clip(
            np.quantile(scores, quantile_levels).astype(np.float64),
            0.0,
            1.0,
        )
    )

def _baseline_threshold_selection_key(
    *,
    mean_activity: float,
    mean_error: float,
    null_violation: float,
    null_probability: float,
    target_budget: int,
    parameter_key: float,
) -> tuple[float, ...]:
    """Rank deterministic baseline thresholds by budget interpretation first."""

    target_budget = float(target_budget)
    if mean_activity <= target_budget + 1e-8:
        return (
            0.0,
            target_budget - mean_activity,
            mean_error,
            null_violation,
            null_probability,
            parameter_key,
        )
    return (
        1.0,
        mean_activity - target_budget,
        mean_error,
        null_violation,
        null_probability,
        parameter_key,
    )

def _baseline_log_status(
    *,
    mean_activity: float,
    target_budget: int,
    null_violation: float,
) -> dict[str, Any]:
    """Build user-facing baseline search status flags for threshold-search logs."""

    tolerance = _baseline_budget_match_tolerance(target_budget)
    return {
        "under_budget": bool(float(mean_activity) <= float(target_budget) + 1e-8),
        "budget_match_within_tolerance": bool(abs(float(mean_activity) - float(target_budget)) <= tolerance),
        "null_cap_satisfied": bool(float(null_violation) <= 1e-8),
        "budget_match_tolerance": float(tolerance),
    }

def _activity_only_metrics(
    mean_activity: float,
    target_budget: int,
    null_probability: float,
) -> dict[str, Any]:
    """Build the minimal metric payload needed for activity-only gate calibration."""

    budget_excess = max(float(mean_activity) - float(target_budget), 0.0)
    budget_slack = max(float(target_budget) - float(mean_activity), 0.0)
    return {
        "localization": {"mean_error": 0.0},
        "activity": {
            "budget_gap": budget_excess,
            "budget_excess": budget_excess,
            "budget_slack": budget_slack,
            "mean_activity": float(mean_activity),
            "null_report_probability": float(null_probability),
        },
        "geometry": {},
    }

def _select_baseline_gate_parameter(
    candidates: np.ndarray,
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
    prefer_higher_parameter: bool,
    evaluate_activity: Callable[[float], tuple[float, float]],
    activity_target_weight_override: float | None = None,
    strict_budget_enforcement: bool = False,
) -> float:
    """Choose one baseline gate parameter with a budget-first policy and soft null penalties."""

    best_feasible_key: tuple[float, ...] | None = None
    best_feasible_parameter: float | None = None
    best_fallback_key: tuple[float, ...] | None = None
    best_fallback_parameter: float | None = None

    for candidate in candidates:
        parameter = float(candidate)
        mean_activity, null_probability = evaluate_activity(parameter)
        metrics = _activity_only_metrics(mean_activity, target_budget, null_probability)
        scores = _selection_scores_from_metrics(
            metrics,
            config,
            geometry_aware=False,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
            activity_target_weight_override=activity_target_weight_override,
        )
        budget_violation, _, null_violation = _activity_constraint_penalties(
            metrics,
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
        parameter_key = -parameter if prefer_higher_parameter else parameter
        if _baseline_budget_target_feasible(
            scores,
            budget_violation=budget_violation,
        ):
            if strict_budget_enforcement:
                feasible_key = (
                    scores["calibration_score"],
                    mean_activity,
                    null_probability,
                    parameter_key,
                )
            else:
                feasible_key = (
                    scores["calibration_score"],
                    null_probability,
                    parameter_key,
                )
            if best_feasible_key is None or feasible_key < best_feasible_key:
                best_feasible_key = feasible_key
                best_feasible_parameter = parameter

        weighted_budget_violation = _weighted_selection_budget_penalty(
            0.0,
            scores["selection_activity_cap_violation"],
            scores["selection_activity_floor_violation"],
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
        if strict_budget_enforcement:
            fallback_objective = (
                scores["calibration_score"]
                + weighted_budget_violation
                + config.training.selection_null_report_weight * null_violation
            )
            if _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
                dense_collapse_flag = 1 if scores["selection_activity_cap_violation"] > 1e-8 else 0
                underuse_flag = 1 if scores["selection_activity_floor_violation"] > 1e-8 else 0
                fallback_key = (
                    dense_collapse_flag,
                    underuse_flag,
                    fallback_objective,
                    weighted_budget_violation,
                    null_violation,
                    scores["selection_activity_target_deviation"],
                    null_probability,
                    parameter_key,
                )
            else:
                fallback_key = (
                    fallback_objective,
                    weighted_budget_violation,
                    null_violation,
                    scores["selection_activity_target_deviation"],
                    null_probability,
                    parameter_key,
                )
        elif _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
            dense_collapse_flag = 1 if scores["selection_activity_cap_violation"] > 1e-8 else 0
            underuse_flag = 1 if scores["selection_activity_floor_violation"] > 1e-8 else 0
            fallback_key = (
                dense_collapse_flag,
                underuse_flag,
                weighted_budget_violation,
                null_violation,
                config.training.selection_null_report_weight * null_violation,
                null_probability,
                -mean_activity,
                parameter_key,
            )
        else:
            fallback_key = _baseline_threshold_selection_key(
                mean_activity=mean_activity,
                mean_error=scores["selection_error"],
                null_violation=null_violation,
                null_probability=null_probability,
                target_budget=target_budget,
                parameter_key=parameter_key,
            )
        if best_fallback_key is None or fallback_key < best_fallback_key:
            best_fallback_key = fallback_key
            best_fallback_parameter = parameter

    if best_feasible_parameter is not None:
        return best_feasible_parameter
    if best_fallback_parameter is None:
        raise RuntimeError("Failed to calibrate any baseline gate parameter candidate.")
    return best_fallback_parameter

@torch.no_grad()
def _cache_dense_latent_batches(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    include_received_power_scores: bool = False,
) -> list[dict[str, Any]]:
    """Cache dense-model latents and batch metadata for repeated exact gate evaluation."""

    model.eval()
    cached_batches: list[dict[str, Any]] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        if isinstance(model, EdgeTriggeredLocalizationSystem):
            latents = model.encoder(batch["features"]).detach().cpu()
        else:
            latents = model.projector(batch["features"]).detach().cpu()
        cached_batch: dict[str, Any] = {
            "trajectory_ids": list(batch["trajectory_ids"]),
            "window_starts": batch["window_starts"].detach().cpu(),
            "lengths": batch["lengths"].detach().cpu(),
            "time": batch["time"].detach().cpu(),
            "positions": batch["positions"].detach().cpu(),
            "sequence_mask": batch["sequence_mask"].detach().cpu(),
            "evaluation_mask": batch["evaluation_mask"].detach().cpu(),
            "latents": latents,
        }
        if include_received_power_scores:
            cached_batch["received_power_scores"] = _received_power_scores(batch).detach().cpu()
        cached_batches.append(cached_batch)
    return cached_batches

@torch.no_grad()
def _evaluate_dense_cached_latents(
    model: nn.Module,
    cached_batches: list[dict[str, Any]],
    device: torch.device,
    target_budget: int,
    config: ExperimentConfig,
    gate_mode: str,
    threshold: float | None = None,
    random_probability: float | None = None,
    seed: int = 7,
    collect_bundle: bool = False,
    chart_representation: str = "head",
) -> dict[str, Any]:
    """Evaluate a dense baseline exactly for one gate parameter while reusing cached latents."""

    model.eval()
    rng = np.random.default_rng(seed)
    bundles = []
    metrics_only: list[dict[str, Any]] = []
    drift_state_cache: dict[str, Tensor] = {}
    fusion_fn = model.forward_from_latents

    for cached_batch in cached_batches:
        batch = _move_batch(cached_batch, device)
        latents = batch["latents"]

        if gate_mode == "dense":
            actions = torch.ones(latents.shape[:-1], device=device, dtype=latents.dtype)
            probabilities = actions
        elif gate_mode == "uniform_random":
            probability_value = (
                float(random_probability)
                if random_probability is not None
                else target_budget / float(latents.shape[2])
            )
            probability_value = min(max(probability_value, 0.0), 1.0)
            probabilities = torch.full(latents.shape[:-1], probability_value, device=device, dtype=latents.dtype)
            random_values = rng.random(size=probabilities.shape)
            actions = torch.from_numpy((random_values < probability_value).astype(np.float32)).to(device)
        elif gate_mode == "received_power":
            scores = batch["received_power_scores"]
            actions = (scores >= float(threshold)).to(latents.dtype)
            probabilities = actions
        elif gate_mode == "latent_drift":
            initial_last_report = torch.zeros(
                latents.shape[0],
                latents.shape[2],
                latents.shape[3],
                device=device,
                dtype=latents.dtype,
            )
            window_starts = batch["window_starts"].detach().cpu().tolist()
            for batch_index, (trajectory_id, window_start) in enumerate(
                zip(batch["trajectory_ids"], window_starts)
            ):
                if window_start > 0 and trajectory_id in drift_state_cache:
                    initial_last_report[batch_index] = drift_state_cache[trajectory_id].to(device)
            _, actions, final_last_report = _simulate_drift_actions(
                latents,
                float(threshold),
                initial_last_report=initial_last_report,
            )
            for batch_index, trajectory_id in enumerate(batch["trajectory_ids"]):
                drift_state_cache[trajectory_id] = final_last_report[batch_index].detach()
            probabilities = actions
        else:
            raise KeyError(f"Unsupported gate mode {gate_mode}.")

        outputs = fusion_fn(
            latents=latents,
            report_probabilities=probabilities,
            report_actions=actions,
        )
        if collect_bundle:
            bundles.append(
                _gather_split_bundle(
                    batch["trajectory_ids"],
                    batch,
                    outputs,
                    localization_dim=config.model.localization_dim,
                    chart_dim=config.model.chart_dim,
                    chart_representation=chart_representation,
                )
            )
        else:
            bundle = _gather_split_bundle(
                batch["trajectory_ids"],
                batch,
                outputs,
                localization_dim=config.model.localization_dim,
                chart_dim=config.model.chart_dim,
                chart_representation=chart_representation,
            )
            metrics_only.append(_summarize_bundle(bundle, target_budget, config.evaluation))

    if collect_bundle:
        merged = _merge_bundles(bundles)
        metrics = _summarize_bundle(merged, target_budget, config.evaluation)
    else:
        merged = _empty_bundle(config.model.localization_dim, config.model.chart_dim)
        metrics = _average_metric_dicts(metrics_only)
    return {
        "threshold": threshold,
        "random_probability": random_probability,
        "bundle": merged,
        "metrics": metrics,
    }

def _select_baseline_gate_payload(
    model: nn.Module,
    cached_batches: list[dict[str, Any]],
    *,
    device: torch.device,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
    gate_mode: str,
    candidates: np.ndarray,
    prefer_higher_parameter: bool,
    seed: int = 7,
    chart_representation: str = "head",
    activity_target_weight_override: float | None = None,
    search_logger: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Choose one baseline gate parameter using full validation metrics with budget-first ranking."""

    best_feasible_key: tuple[float, ...] | None = None
    best_feasible_payload: dict[str, Any] | None = None
    best_fallback_key: tuple[float, ...] | None = None
    best_fallback_payload: dict[str, Any] | None = None
    best_budget_match_key: tuple[float, ...] | None = None
    best_budget_match_payload: dict[str, Any] | None = None
    search_started_at_utc = _utc_now_iso()
    search_start_time = time.time()
    candidate_count = int(len(candidates))

    if search_logger is not None:
        search_logger(
            {
                "event": "search_started",
                "gate_mode": gate_mode,
                "candidate_count": candidate_count,
                "search_started_at_utc": search_started_at_utc,
            }
        )

    for candidate_index, candidate in enumerate(candidates, start=1):
        parameter = float(candidate)
        if gate_mode == "uniform_random":
            payload = _evaluate_dense_cached_latents(
                model=model,
                cached_batches=cached_batches,
                device=device,
                target_budget=target_budget,
                config=config,
                gate_mode=gate_mode,
                random_probability=parameter,
                seed=seed,
                collect_bundle=False,
                chart_representation=chart_representation,
            )
        else:
            payload = _evaluate_dense_cached_latents(
                model=model,
                cached_batches=cached_batches,
                device=device,
                target_budget=target_budget,
                config=config,
                gate_mode=gate_mode,
                threshold=parameter,
                seed=seed,
                collect_bundle=False,
                chart_representation=chart_representation,
            )
        metrics = payload["metrics"]
        scores = _selection_scores_from_metrics(
            metrics,
            config,
            geometry_aware=False,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
            activity_target_weight_override=activity_target_weight_override,
        )
        mean_error = scores["selection_error"]
        mean_activity = scores["selection_activity"]
        budget_violation, null_probability, null_violation = _activity_constraint_penalties(
            metrics,
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
        parameter_key = -parameter if prefer_higher_parameter else parameter
        feasible = _baseline_budget_target_feasible(
            scores,
            budget_violation=budget_violation,
        )
        if feasible:
            feasible_key = (
                scores["calibration_score"],
                mean_error,
                null_probability,
                -mean_activity,
                parameter_key,
            )
            if best_feasible_key is None or feasible_key < best_feasible_key:
                best_feasible_key = feasible_key
                best_feasible_payload = payload
        if _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
            weighted_budget_violation = _weighted_selection_budget_penalty(
                0.0,
                scores["selection_activity_cap_violation"],
                scores["selection_activity_floor_violation"],
                config,
                target_budget=target_budget,
                lambda_cc=lambda_cc,
            )
            dense_collapse_flag = 1 if scores["selection_activity_cap_violation"] > 1e-8 else 0
            underuse_flag = 1 if scores["selection_activity_floor_violation"] > 1e-8 else 0
            fallback_key = (
                dense_collapse_flag,
                underuse_flag,
                weighted_budget_violation,
                null_violation,
                config.training.selection_null_report_weight * null_violation,
                null_probability,
                -mean_activity,
                parameter_key,
            )
        else:
            fallback_key = _baseline_threshold_selection_key(
                mean_activity=mean_activity,
                mean_error=mean_error,
                null_violation=null_violation,
                null_probability=null_probability,
                target_budget=target_budget,
                parameter_key=parameter_key,
            )
        if best_fallback_key is None or fallback_key < best_fallback_key:
            best_fallback_key = fallback_key
            best_fallback_payload = payload

        budget_match_key = (
            0.0 if abs(mean_activity - float(target_budget)) <= _baseline_budget_match_tolerance(target_budget) else 1.0,
            abs(mean_activity - float(target_budget)),
            0.0 if mean_activity <= float(target_budget) + 1e-8 else 1.0,
            null_violation,
            mean_error,
            parameter_key,
        )
        if best_budget_match_key is None or budget_match_key < best_budget_match_key:
            best_budget_match_key = budget_match_key
            best_budget_match_payload = payload

        if search_logger is not None:
            best_feasible_parameter = None
            if best_feasible_payload is not None:
                best_feasible_parameter = (
                    best_feasible_payload["random_probability"]
                    if gate_mode == "uniform_random"
                    else best_feasible_payload["threshold"]
                )
            best_fallback_parameter = None
            if best_fallback_payload is not None:
                best_fallback_parameter = (
                    best_fallback_payload["random_probability"]
                    if gate_mode == "uniform_random"
                    else best_fallback_payload["threshold"]
                )
            best_budget_match_parameter = None
            if best_budget_match_payload is not None:
                best_budget_match_parameter = (
                    best_budget_match_payload["random_probability"]
                    if gate_mode == "uniform_random"
                    else best_budget_match_payload["threshold"]
                )
            search_logger(
                {
                    "event": "candidate_evaluated",
                    "gate_mode": gate_mode,
                    "candidate_index": candidate_index,
                    "candidate_count": candidate_count,
                    "candidate_progress": candidate_index / float(max(candidate_count, 1)),
                    "parameter": parameter,
                    "threshold": None if gate_mode == "uniform_random" else parameter,
                    "random_probability": parameter if gate_mode == "uniform_random" else None,
                    "selection_mean_error": mean_error,
                    "selection_mean_activity": mean_activity,
                    "selection_null_report_probability": null_probability,
                    "selection_calibration_score": scores["calibration_score"],
                    "selection_budget_violation": budget_violation,
                    "selection_null_violation": null_violation,
                    "selection_activity_target_deviation": scores["selection_activity_target_deviation"],
                    **_baseline_log_status(
                        mean_activity=mean_activity,
                        target_budget=target_budget,
                        null_violation=null_violation,
                    ),
                    "exact_feasibility_satisfied": bool(feasible),
                    "best_exact_feasibility_parameter_so_far": best_feasible_parameter,
                    "best_budget_match_parameter_so_far": best_budget_match_parameter,
                    "best_fallback_parameter_so_far": best_fallback_parameter,
                }
            )

    selected_source = "feasible" if best_feasible_payload is not None else "fallback"
    if best_feasible_payload is not None:
        selected_payload = best_feasible_payload
    elif best_fallback_payload is None:
        raise RuntimeError("Failed to calibrate any baseline gate parameter candidate.")
    else:
        selected_payload = best_fallback_payload
    if search_logger is not None:
        selected_parameter = (
            selected_payload["random_probability"]
            if gate_mode == "uniform_random"
            else selected_payload["threshold"]
        )
        search_logger(
            {
                "event": "search_completed",
                "gate_mode": gate_mode,
                "candidate_count": candidate_count,
                "selected_source": selected_source,
                "selected_parameter": selected_parameter,
                "selected_threshold": None if gate_mode == "uniform_random" else selected_parameter,
                "selected_random_probability": selected_parameter if gate_mode == "uniform_random" else None,
                **_runtime_metadata(search_started_at_utc, time.time() - search_start_time),
            }
        )
    return selected_payload

def _selection_activity_target_weight(
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> float:
    """Return the weight applied to absolute mean-activity deviation during selection."""

    weight = float(config.training.selection_activity_target_weight)
    override = config.training.lambda0_activity_target_weight_override
    if override is not None and _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
        return float(override)
    if override is not None and math.isclose(float(lambda_cc), 0.0, abs_tol=1e-12):
        return float(override)
    return weight

def _strict_budget_activity_target_weight(
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> float:
    """Return a stricter activity-target weight for methods with poor budget compliance."""

    return max(
        STRICT_BUDGET_ACTIVITY_TARGET_WEIGHT,
        _selection_activity_target_weight(
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        ),
    )

def _sparse_activity_target_weight_override(
    method: str,
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> float | None:
    """Return any method-specific selection-time activity-target weight override."""

    base_method = _base_sparse_method_name(method)
    if base_method == "etdi_ema":
        return max(
            STRICT_BUDGET_ACTIVITY_TARGET_WEIGHT,
            _selection_activity_target_weight(
                config,
                target_budget=target_budget,
                lambda_cc=lambda_cc,
            ),
        )
    if _strict_sparse_budget_enforcement(method, target_budget):
        return _strict_budget_activity_target_weight(
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
    return None

def _weighted_selection_budget_penalty(
    selection_gap: float,
    selection_activity_cap_violation: float,
    selection_activity_floor_violation: float,
    config: ExperimentConfig,
    *,
    target_budget: int,
    lambda_cc: float,
) -> float:
    """Return the selection-time budget penalty, with extra weight only for full-budget collapse."""

    base_penalty = max(
        float(selection_gap),
        float(selection_activity_cap_violation),
        float(selection_activity_floor_violation),
    )
    upper_bound = _sparse_full_budget_mean_activity_upper_bound(target_budget, config, lambda_cc)
    lower_bound = _sparse_full_budget_mean_activity_lower_bound(target_budget, config, lambda_cc)
    if upper_bound is None and lower_bound is None:
        return base_penalty
    activity_cap_weight = float(config.training.selection_full_budget_activity_cap_weight)
    override = config.training.lambda0_full_budget_activity_cap_weight_override
    if override is not None and _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
        activity_cap_weight = float(override)
    activity_floor_weight = activity_cap_weight
    floor_override = config.training.lambda0_full_budget_activity_floor_weight_override
    if floor_override is not None and _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
        activity_floor_weight = float(floor_override)
    return max(
        float(selection_gap),
        activity_cap_weight * float(selection_activity_cap_violation),
        activity_floor_weight * float(selection_activity_floor_violation),
    )

def _geometry_selection_score(
    metrics: dict[str, Any],
    config: ExperimentConfig,
) -> tuple[float, float, float, float]:
    """Reduce TW/CT/KS metrics to a single lower-is-better geometry score."""

    geometry = metrics.get("geometry", {})
    tw_values = [
        float(geometry[key])
        for key in (f"trustworthiness_{k}" for k in config.evaluation.trustworthiness_neighbors)
        if key in geometry
    ]
    ct_values = [
        float(geometry[key])
        for key in (f"continuity_{k}" for k in config.evaluation.continuity_neighbors)
        if key in geometry
    ]
    avg_tw = float(np.mean(tw_values)) if tw_values else float("nan")
    avg_ct = float(np.mean(ct_values)) if ct_values else float("nan")
    ks = float(geometry["kruskal_stress"]) if "kruskal_stress" in geometry else float("nan")

    penalties = []
    if tw_values:
        penalties.append(1.0 - avg_tw)
    if ct_values:
        penalties.append(1.0 - avg_ct)
    if np.isfinite(ks):
        penalties.append(ks)
    geometry_score = float(np.sum(penalties)) if penalties else 0.0
    return geometry_score, avg_tw, avg_ct, ks

def _threshold_calibration_mode(config: ExperimentConfig) -> str:
    """Return the threshold calibration policy."""

    del config
    return "every_epoch"

def _selection_scores_from_metrics(
    metrics: dict[str, Any],
    config: ExperimentConfig,
    *,
    geometry_aware: bool,
    target_budget: int,
    lambda_cc: float,
    activity_target_weight_override: float | None = None,
) -> dict[str, float]:
    """Reduce one ETDI metric bundle to scalar objectives used for selection and logging."""

    selection_error = float(metrics["localization"]["mean_error"])
    selection_gap = float(metrics["activity"]["budget_gap"])
    selection_activity = float(metrics["activity"]["mean_activity"])
    selection_activity_cap_violation = _sparse_activity_cap_violation(
        selection_activity,
        target_budget,
        config,
        lambda_cc,
    )
    selection_activity_floor_violation = _sparse_activity_floor_violation(
        selection_activity,
        target_budget,
        config,
        lambda_cc,
    )
    selection_activity_target_deviation = abs(selection_activity - float(target_budget))
    selection_activity_target_weight = (
        float(activity_target_weight_override)
        if activity_target_weight_override is not None
        else _selection_activity_target_weight(
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
    )
    selection_budget_penalty = max(
        selection_gap,
        selection_activity_cap_violation,
        selection_activity_floor_violation,
    )
    weighted_selection_budget_penalty = _weighted_selection_budget_penalty(
        selection_gap,
        selection_activity_cap_violation,
        selection_activity_floor_violation,
        config,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
    )
    selection_null_probability = float(metrics["activity"]["null_report_probability"])
    selection_null_violation = max(
        selection_null_probability - config.training.selection_max_null_report_probability,
        0.0,
    )
    geometry_score, avg_tw, avg_ct, ks = _geometry_selection_score(metrics, config)
    geometry_weight = config.training.selection_geometry_weight if geometry_aware else 0.0
    calibration_geometry_weight = (
        config.training.threshold_calibration_geometry_weight if geometry_aware else 0.0
    )
    localization_score = (
        selection_error
        + weighted_selection_budget_penalty
        + selection_activity_target_weight * selection_activity_target_deviation
        + config.training.selection_null_report_weight * selection_null_violation
        + geometry_weight * geometry_score
    )
    if geometry_aware:
        chart_score = (
            geometry_score
            + config.training.chart_selection_localization_weight * selection_error
            + config.training.chart_selection_budget_gap_weight * weighted_selection_budget_penalty
            + config.training.selection_null_report_weight * selection_null_violation
        )
        scheduler_score = localization_score + config.training.sparse_scheduler_chart_weight * chart_score
    else:
        # Strict ablation: when channel charting is disabled, neither the chart-best
        # checkpoint nor the scheduler should depend on geometry metrics.
        chart_score = localization_score
        scheduler_score = localization_score
    calibration_score = (
        selection_error
        + selection_activity_target_weight * selection_activity_target_deviation
        + calibration_geometry_weight * geometry_score
    )
    return {
        "selection_error": selection_error,
        "selection_gap": selection_gap,
        "selection_activity": selection_activity,
        "selection_activity_cap_violation": selection_activity_cap_violation,
        "selection_activity_floor_violation": selection_activity_floor_violation,
        "selection_activity_target_deviation": selection_activity_target_deviation,
        "selection_budget_penalty": selection_budget_penalty,
        "selection_null_probability": selection_null_probability,
        "selection_null_violation": selection_null_violation,
        "geometry_score": geometry_score,
        "avg_trustworthiness": avg_tw,
        "avg_continuity": avg_ct,
        "kruskal_stress": ks,
        "localization_score": localization_score,
        "chart_score": chart_score,
        "scheduler_score": scheduler_score,
        "calibration_score": calibration_score,
    }

def _sparse_checkpoint_selection_key(
    checkpoint: SparseCheckpoint,
    *,
    config: ExperimentConfig,
    target_budget: int,
    lambda_cc: float,
    objective: str,
    strict_budget_enforcement: bool = False,
    budget_band_enforcement: bool = False,
    activity_band_bounds: tuple[float, float] | None = None,
) -> tuple[float, ...]:
    """Return a feasibility-first ordering key for sparse checkpoint selection."""

    if objective == "localization":
        primary_score = float(checkpoint.localization_score)
        secondary_score = float(checkpoint.selection_error)
    elif objective == "chart":
        primary_score = float(checkpoint.chart_score)
        secondary_score = float(checkpoint.geometry_score)
    else:
        raise KeyError(f"Unsupported sparse checkpoint objective {objective!r}.")

    if not np.isfinite(primary_score):
        primary_score = float("inf")
    if not np.isfinite(secondary_score):
        secondary_score = float("inf")

    selection_activity = float(checkpoint.selection_activity)
    if not np.isfinite(selection_activity):
        selection_activity = float("inf")
    target_deviation = (
        abs(selection_activity - float(target_budget))
        if np.isfinite(selection_activity)
        else float("inf")
    )
    null_violation = float(checkpoint.selection_null_violation)
    if not np.isfinite(null_violation):
        null_violation = float("inf")

    if budget_band_enforcement:
        band_violation = _activity_band_violation(
            selection_activity,
            target_budget,
            config,
            activity_band_bounds=activity_band_bounds,
        )
        over_band_flag = (
            1.0
            if _activity_band_overuse_violation(
                selection_activity,
                target_budget,
                config,
                activity_band_bounds=activity_band_bounds,
            )
            > 1e-8
            else 0.0
        )
        over_target_flag = 1.0 if selection_activity > float(target_budget) + 1e-8 else 0.0
        infeasible_flag = 1.0 if (band_violation > 1e-8 or null_violation > 1e-8) else 0.0
        return (
            infeasible_flag,
            float(band_violation),
            over_band_flag,
            null_violation,
            target_deviation,
            over_target_flag,
            primary_score,
            secondary_score,
            float(checkpoint.epoch),
        )

    if not strict_budget_enforcement:
        return (
            primary_score,
            secondary_score,
            float(checkpoint.epoch),
        )

    weighted_budget_violation = _weighted_selection_budget_penalty(
        checkpoint.selection_gap,
        checkpoint.selection_activity_cap_violation,
        checkpoint.selection_activity_floor_violation,
        config,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
    )
    if not np.isfinite(weighted_budget_violation):
        weighted_budget_violation = float("inf")
    infeasible_flag = 1.0 if (weighted_budget_violation > 1e-8 or null_violation > 1e-8) else 0.0

    if _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
        dense_collapse_flag = 1.0 if checkpoint.selection_activity_cap_violation > 1e-8 else 0.0
        underuse_flag = 1.0 if checkpoint.selection_activity_floor_violation > 1e-8 else 0.0
        return (
            infeasible_flag,
            dense_collapse_flag,
            underuse_flag,
            float(weighted_budget_violation),
            null_violation,
            target_deviation,
            primary_score,
            secondary_score,
            float(checkpoint.epoch),
        )
    return (
        infeasible_flag,
        float(weighted_budget_violation),
        null_violation,
        target_deviation,
        primary_score,
        secondary_score,
        float(checkpoint.epoch),
    )

def _evaluate_selection_threshold(
    model: EdgeTriggeredLocalizationSystem,
    loader: DataLoader,
    device: torch.device,
    target_budget: int,
    threshold: float,
    config: ExperimentConfig,
    *,
    chart_representation: str,
    activity_target_weight_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate one fixed ETDI deployment threshold without re-running threshold search."""

    return _evaluate_etdi_model(
        model=model,
        loader=loader,
        device=device,
        target_budget=target_budget,
        threshold=threshold,
        config=config,
        collect_bundle=False,
        chart_representation=chart_representation,
    )

def _selection_delta(current: float, previous: float | None) -> float:
    """Return one evaluation-to-evaluation delta when a previous value exists."""

    if previous is None or not np.isfinite(previous):
        return 0.0
    return float(current - previous)

def _threshold_decision_for_epoch(
    model: EdgeTriggeredLocalizationSystem,
    loader: DataLoader,
    device: torch.device,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
    epoch: int,
    chart_representation: str,
    geometry_aware: bool,
    current_threshold: float | None,
    activity_target_weight_override: float | None = None,
    budget_band_enforcement: bool = False,
    activity_band_bounds: tuple[float, float] | None = None,
) -> ThresholdCalibrationDecision:
    """Calibrate the ETDI threshold on every evaluation epoch."""

    reason = "initial" if current_threshold is None else "every_epoch"
    payload = _calibrate_etdi_threshold(
        model=model,
        loader=loader,
        device=device,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
        config=config,
        chart_representation=chart_representation,
        geometry_aware=geometry_aware,
        activity_target_weight_override=activity_target_weight_override,
        budget_band_enforcement=budget_band_enforcement,
        activity_band_bounds=activity_band_bounds,
    )
    return ThresholdCalibrationDecision(
        payload=payload,
        recalibrated=True,
        reason=reason,
        epochs_since_recalibration=0,
        searched_candidates=_threshold_search_candidate_count(
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        ),
    )

def _build_dataloaders(config: ExperimentConfig, seed: int) -> dict[str, DataLoader]:
    """Construct the dataloaders needed for dense, sparse, and evaluation flows."""

    def _make_dataset(
        split: str,
        stride: int,
        sequence_length: int,
        supervision_filter: str | None = None,
    ) -> PreparedDichasusDataset:
        """Create one prepared dataset view for a split and supervision mode."""

        return PreparedDichasusDataset(
            config.dataset.processed_dir,
            split=split,
            supervision_filter=supervision_filter,
            standardize=config.dataset.standardize,
            sequence_length=sequence_length,
            stride=stride,
        )

    def _make_stateful_loader(
        split: str,
        stride: int,
        sequence_length: int,
        shuffle_trajectories: bool,
        supervision_filter: str | None = None,
    ) -> DataLoader:
        """Create a loader that preserves window order within each trajectory."""

        dataset = _make_dataset(
            split=split,
            stride=stride,
            sequence_length=sequence_length,
            supervision_filter=supervision_filter,
        )
        return DataLoader(
            dataset,
            batch_sampler=TrajectoryWindowBatchSampler(
                dataset,
                batch_size=config.training.batch_size,
                shuffle_trajectories=shuffle_trajectories,
                seed=seed,
            ),
            num_workers=config.training.num_workers,
            collate_fn=collate_trajectory_batch,
        )

    def _make_window_loader(
        split: str,
        stride: int,
        sequence_length: int,
        shuffle_windows: bool,
        supervision_filter: str | None = None,
    ) -> DataLoader:
        """Create a standard window-batched loader without state carry-over."""

        dataset = _make_dataset(
            split=split,
            stride=stride,
            sequence_length=sequence_length,
            supervision_filter=supervision_filter,
        )
        return DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=shuffle_windows,
            num_workers=config.training.num_workers,
            collate_fn=collate_trajectory_batch,
        )

    train_supervision_filter = (
        "labeled" if config.dataset.labeled_train_trajectories else None
    )
    sparse_sequence_length = (
        config.training.sparse_sequence_length
        if config.training.sparse_sequence_length is not None
        else config.training.sequence_length
    )
    sparse_train_window_stride = config.training.sparse_train_window_stride
    if sparse_train_window_stride is None:
        sparse_train_window_stride = (
            sparse_sequence_length
            if config.training.sparse_sequence_length is not None
            else config.training.train_window_stride
        )

    dataloaders = {
        "train": _make_stateful_loader(
            split="train",
            stride=config.training.train_window_stride,
            sequence_length=config.training.sequence_length,
            shuffle_trajectories=True,
        ),

        "train_dense": _make_window_loader(
            split="train",
            stride=config.training.train_window_stride,
            sequence_length=config.training.sequence_length,
            shuffle_windows=True,
            supervision_filter=train_supervision_filter,
        ),

        "train_sparse": _make_stateful_loader(
            split="train",
            stride=sparse_train_window_stride,
            sequence_length=sparse_sequence_length,
            shuffle_trajectories=True,
            supervision_filter=train_supervision_filter,
        ),
        "test": _make_stateful_loader(
            split="test",
            stride=config.training.eval_window_stride,
            sequence_length=config.training.sequence_length,
            shuffle_trajectories=False,
        ),
    }

    if config.dataset.unlabeled_train_trajectories:
        dataloaders["train_dense_unlabeled"] = _make_window_loader(
            split="train",
            stride=config.training.train_window_stride,
            sequence_length=config.training.sequence_length,
            shuffle_windows=True,
            supervision_filter="unlabeled",
        )
        dataloaders["train_sparse_unlabeled"] = _make_stateful_loader(
            split="train",
            stride=sparse_train_window_stride,
            sequence_length=sparse_sequence_length,
            shuffle_trajectories=True,
            supervision_filter="unlabeled",
        )
    if config.dataset.val_trajectories:
        dataloaders["val"] = _make_stateful_loader(
            split="val",
            stride=config.training.eval_window_stride,
            sequence_length=config.training.sequence_length,
            shuffle_trajectories=False,
        )
    else:
        if not config.dataset.labeled_train_trajectories:
            raise ValueError("No validation trajectories are configured and there are no labeled train trajectories for selection diagnostics.")
        dataloaders["selection"] = _make_stateful_loader(
            split="train",
            supervision_filter="labeled",
            stride=config.training.eval_window_stride,
            sequence_length=config.training.sequence_length,
            shuffle_trajectories=False,
        )
    return dataloaders

def _selection_split_name(dataloaders: dict[str, DataLoader]) -> str:
    """Return the split used for model selection diagnostics."""

    return "val" if "val" in dataloaders else "selection"

def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move every tensor in a batch to the target device."""

    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved

def _full_activity_mask(batch: dict[str, Any]) -> Tensor:
    """Return an all-active mask matching the batch `[B, T, A]` shape."""

    shape = batch["features"].shape[:3]
    return torch.ones(shape, device=batch["features"].device, dtype=batch["features"].dtype)

def _received_power_scores(batch: dict[str, Any]) -> Tensor:
    """Score each array by mean received power over its CSI tensor."""

    csi = batch["csi_complex"].reshape(batch["csi_complex"].shape[0], batch["csi_complex"].shape[1], batch["csi_complex"].shape[2], -1)
    return torch.mean(torch.abs(csi) ** 2, dim=-1)

def _set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    """Forward the current epoch to samplers that support deterministic reshuffling."""

    sampler = getattr(loader, "batch_sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)

def _build_trigger_initial_state(
    model: EdgeTriggeredLocalizationSystem,
    batch: dict[str, Any],
    device: torch.device,
    state_cache: dict[str, dict[str, Tensor]],
) -> dict[str, Tensor] | None:
    """Rehydrate recurrent trigger state from cached trajectory windows."""

    if model.trigger is None:
        return None

    trajectory_ids = batch["trajectory_ids"]
    window_starts = batch["window_starts"].detach().cpu().tolist()
    batch_size = len(trajectory_ids)

    if isinstance(model.trigger, EMADriftTrigger):
        ema = torch.zeros(
            batch_size,
            NUM_ARRAYS,
            model.trigger.latent_dim,
            device=device,
        )
        for batch_index, (trajectory_id, window_start) in enumerate(zip(trajectory_ids, window_starts)):
            # Restore cached trigger state for continuation windows.
            if window_start > 0 and trajectory_id in state_cache:
                ema[batch_index] = state_cache[trajectory_id]["ema"].to(device)
        return {"ema": ema}

    if isinstance(model.trigger, RecurrentNoveltyTrigger):
        hidden = torch.zeros(
            batch_size,
            NUM_ARRAYS,
            model.trigger.hidden_dim,
            device=device,
        )
        last_report = torch.zeros(
            batch_size,
            NUM_ARRAYS,
            model.trigger.latent_dim,
            device=device,
        )
        for batch_index, (trajectory_id, window_start) in enumerate(zip(trajectory_ids, window_starts)):
            if window_start > 0 and trajectory_id in state_cache:
                cached_state = state_cache[trajectory_id]
                hidden[batch_index] = cached_state["hidden"].to(device)
                last_report[batch_index] = cached_state["last_report"].to(device)
        return {"hidden": hidden, "last_report": last_report}

    return None

def _update_trigger_state_cache(
    batch: dict[str, Any],
    final_state: dict[str, Tensor],
    state_cache: dict[str, dict[str, Tensor]],
) -> None:
    """Store the final trigger state for each trajectory in the current batch."""

    if not final_state:
        return
    for batch_index, trajectory_id in enumerate(batch["trajectory_ids"]):
        state_cache[trajectory_id] = {
            key: value[batch_index].detach()
            for key, value in final_state.items()
        }

def _simulate_drift_actions(
    latents: Tensor,
    threshold: float,
    initial_last_report: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Simulate latent-drift gating with optional carried-over report state."""

    batch_size, seq_len, num_arrays, latent_dim = latents.shape
    if initial_last_report is None:
        last_report = latents.new_zeros(batch_size, num_arrays, latent_dim)
    else:
        last_report = initial_last_report
    scores = []
    actions = []

    for step in range(seq_len):
        latent_t = latents[:, step]
        score_t = torch.linalg.vector_norm(latent_t - last_report, dim=-1)
        action_t = (score_t >= threshold).to(latents.dtype)

        last_report = action_t.unsqueeze(-1) * latent_t + (1.0 - action_t.unsqueeze(-1)) * last_report
        scores.append(score_t)
        actions.append(action_t)
    return torch.stack(scores, dim=1), torch.stack(actions, dim=1), last_report.detach()

def _valid_time_mask(batch: dict[str, Any]) -> np.ndarray:
    """Return the valid timestep mask as a NumPy array."""

    return batch["sequence_mask"].detach().cpu().numpy()

def _flatten_with_mask(tensor: Tensor, mask: Tensor) -> np.ndarray:
    """Flatten a batched tensor after discarding masked-out timesteps."""

    expanded_mask = mask
    while expanded_mask.ndim < tensor.ndim:
        expanded_mask = expanded_mask.unsqueeze(-1)
    flat = tensor[expanded_mask.expand_as(tensor)]
    return flat.detach().cpu().numpy().reshape(-1, tensor.shape[-1])

def _calibrate_static_threshold(
    scores: list[np.ndarray],
    masks: list[np.ndarray],
    target_budget: int,
    grid_size: int,
    max_null_report_probability: float,
    null_report_weight: float,
    config: ExperimentConfig,
    lambda_cc: float,
    activity_target_weight_override: float | None = None,
    strict_budget_enforcement: bool = False,
) -> float:
    """Find the least restrictive feasible score threshold under budget and null caps."""

    valid_scores = []
    for score, mask in zip(scores, masks):
        valid_scores.append(score[mask])
    all_scores = np.concatenate(valid_scores, axis=0)
    min_score = float(np.min(all_scores))
    max_score = float(np.max(all_scores))
    if np.isclose(min_score, max_score):
        return min_score
    thresholds = np.linspace(min_score, max_score, num=grid_size, dtype=np.float64)
    del max_null_report_probability, null_report_weight

    def _evaluate_threshold(threshold: float) -> tuple[float, float]:
        activity = [np.sum(score[mask] >= threshold, axis=-1) for score, mask in zip(scores, masks)]
        flattened_activity = np.concatenate(activity, axis=0)
        return float(np.mean(flattened_activity)), float(np.mean(flattened_activity == 0))

    return _select_baseline_gate_parameter(
        thresholds,
        config,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
        prefer_higher_parameter=False,
        evaluate_activity=_evaluate_threshold,
        activity_target_weight_override=activity_target_weight_override,
        strict_budget_enforcement=strict_budget_enforcement,
    )

def _calibrate_dynamic_threshold(
    latent_sequences: list[np.ndarray],
    mask_sequences: list[np.ndarray],
    target_budget: int,
    grid_size: int,
    max_null_report_probability: float,
    null_report_weight: float,
    config: ExperimentConfig,
    lambda_cc: float,
    activity_target_weight_override: float | None = None,
    strict_budget_enforcement: bool = False,
) -> float:
    """Find the least restrictive feasible drift threshold under budget and null caps."""

    max_norm = max(float(np.linalg.norm(sequence.reshape(-1, sequence.shape[-1]), axis=-1).max()) for sequence in latent_sequences)
    thresholds = np.linspace(0.0, max_norm, num=grid_size, dtype=np.float64)
    del max_null_report_probability, null_report_weight

    def _evaluate_threshold(threshold: float) -> tuple[float, float]:
        activity = []
        for latents, mask in zip(latent_sequences, mask_sequences):
            latents_tensor = torch.from_numpy(latents)
            _, actions, _ = _simulate_drift_actions(
                latents_tensor.unsqueeze(0),
                float(threshold),
            )
            actions_np = actions.squeeze(0).detach().cpu().numpy()
            activity.append(np.sum(actions_np[mask], axis=-1))
        flattened_activity = np.concatenate(activity, axis=0)
        return float(np.mean(flattened_activity)), float(np.mean(flattened_activity == 0))

    return _select_baseline_gate_parameter(
        thresholds,
        config,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
        prefer_higher_parameter=False,
        evaluate_activity=_evaluate_threshold,
        activity_target_weight_override=activity_target_weight_override,
        strict_budget_enforcement=strict_budget_enforcement,
    )

def _calibrate_uniform_random_probability(
    *,
    target_budget: int,
    grid_size: int,
    config: ExperimentConfig,
    lambda_cc: float,
) -> float:
    """Choose one Bernoulli report probability for the uniform-random baseline."""

    del grid_size, config, lambda_cc
    return _uniform_random_budget_probability(target_budget)

def _received_power_threshold_candidates(
    cached_batches: list[dict[str, Any]],
    *,
    grid_size: int,
) -> np.ndarray:
    """Build a threshold grid from cached received-power scores on the selection split."""

    valid_scores = []
    for batch in cached_batches:
        scores = batch["received_power_scores"]
        mask = batch["sequence_mask"].to(torch.bool)
        valid_scores.append(scores[mask].detach().cpu().numpy())
    all_scores = np.concatenate(valid_scores, axis=0)
    min_score = float(np.min(all_scores))
    max_score = float(np.max(all_scores))
    if np.isclose(min_score, max_score):
        return np.asarray([min_score], dtype=np.float64)
    return np.linspace(min_score, max_score, num=grid_size, dtype=np.float64)

def _received_power_threshold_sequences(
    cached_batches: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Extract cached received-power score sequences and valid masks for cheap threshold calibration."""

    scores = []
    masks = []
    for batch in cached_batches:
        scores.append(batch["received_power_scores"].detach().cpu().numpy())
        masks.append(batch["sequence_mask"].detach().cpu().numpy().astype(bool))
    return scores, masks

def _latent_drift_threshold_candidates(
    cached_batches: list[dict[str, Any]],
    *,
    grid_size: int,
) -> np.ndarray:
    """Build a drift-threshold grid from cached latent norms on the selection split."""

    max_norm = 0.0
    for batch in cached_batches:
        latents = batch["latents"]
        mask = batch["sequence_mask"].to(torch.bool)
        norms = torch.linalg.vector_norm(latents, dim=-1)
        if torch.any(mask):
            valid_norms = norms[mask]
            max_norm = max(max_norm, float(valid_norms.max().item()))
    if max_norm <= 0.0:
        return np.asarray([0.0], dtype=np.float64)
    return np.linspace(0.0, max_norm, num=grid_size, dtype=np.float64)

def _cached_latent_sequences(
    cached_batches: list[dict[str, Any]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Reassemble cached latent windows into full trajectories for cheap drift calibration."""

    trajectories: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for batch in cached_batches:
        latents_np = batch["latents"].detach().cpu().numpy()
        mask_np = batch["sequence_mask"].detach().cpu().numpy().astype(bool)
        window_starts = batch["window_starts"].detach().cpu().tolist()
        lengths = batch["lengths"].detach().cpu().tolist()
        for batch_index in range(latents_np.shape[0]):
            trajectory_id = batch["trajectory_ids"][batch_index]
            length = int(lengths[batch_index])
            trajectories.setdefault(trajectory_id, []).append(
                (
                    int(window_starts[batch_index]),
                    latents_np[batch_index, :length],
                    mask_np[batch_index, :length],
                )
            )
    sequences = []
    masks = []
    for trajectory_id in sorted(trajectories.keys()):
        ordered_windows = sorted(trajectories[trajectory_id], key=lambda item: item[0])
        sequences.append(np.concatenate([window[1] for window in ordered_windows], axis=0))
        masks.append(np.concatenate([window[2] for window in ordered_windows], axis=0))
    return sequences, masks

def _select_uniform_random_validation_payload(
    model: nn.Module,
    cached_batches: list[dict[str, Any]],
    *,
    device: torch.device,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
    seed: int,
    activity_target_weight_override: float | None = None,
    search_logger: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Select the URR Bernoulli probability from the closed-form budget rule p=K/A."""

    probability = _uniform_random_budget_probability(target_budget)
    search_started_at_utc = _utc_now_iso()
    search_start_time = time.time()
    payload = _evaluate_dense_cached_latents(
        model=model,
        cached_batches=cached_batches,
        device=device,
        target_budget=target_budget,
        config=config,
        gate_mode="uniform_random",
        random_probability=probability,
        seed=seed,
        collect_bundle=False,
    )
    if search_logger is not None:
        metrics = payload["metrics"]
        scores = _selection_scores_from_metrics(
            metrics,
            config,
            geometry_aware=False,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
            activity_target_weight_override=activity_target_weight_override,
        )
        budget_violation, null_probability, null_violation = _activity_constraint_penalties(
            metrics,
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
        search_logger(
            {
                "event": "search_started",
                "gate_mode": "uniform_random",
                "candidate_count": 1,
                "search_started_at_utc": search_started_at_utc,
                "search_strategy": "closed_form",
            }
        )
        search_logger(
            {
                "event": "candidate_evaluated",
                "gate_mode": "uniform_random",
                "candidate_index": 1,
                "candidate_count": 1,
                "candidate_progress": 1.0,
                "parameter": probability,
                "threshold": None,
                "random_probability": probability,
                "selection_mean_error": scores["selection_error"],
                "selection_mean_activity": scores["selection_activity"],
                "selection_null_report_probability": null_probability,
                "selection_calibration_score": scores["calibration_score"],
                "selection_budget_violation": budget_violation,
                "selection_null_violation": null_violation,
                "selection_activity_target_deviation": scores["selection_activity_target_deviation"],
                **_baseline_log_status(
                    mean_activity=scores["selection_activity"],
                    target_budget=target_budget,
                    null_violation=null_violation,
                ),
                "exact_feasibility_satisfied": True,
                "best_exact_feasibility_parameter_so_far": probability,
                "best_budget_match_parameter_so_far": probability,
                "best_fallback_parameter_so_far": probability,
            }
        )
        search_logger(
            {
                "event": "search_completed",
                "gate_mode": "uniform_random",
                "candidate_count": 1,
                "selected_source": "closed_form",
                "selected_parameter": probability,
                "selected_threshold": None,
                "selected_random_probability": probability,
                "search_strategy": "closed_form",
                **_runtime_metadata(search_started_at_utc, time.time() - search_start_time),
            }
        )
    return payload

def _select_static_threshold_validation_payload(
    model: nn.Module,
    cached_batches: list[dict[str, Any]],
    *,
    device: torch.device,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
    seed: int,
    activity_target_weight_override: float | None = None,
    search_logger: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Select the received-power threshold using full validation metrics."""

    thresholds = _received_power_threshold_candidates(
        cached_batches,
        grid_size=config.model.trigger.threshold_grid_size,
    )
    score_sequences, mask_sequences = _received_power_threshold_sequences(cached_batches)
    anchor_threshold = _calibrate_static_threshold(
        scores=score_sequences,
        masks=mask_sequences,
        target_budget=target_budget,
        grid_size=config.model.trigger.threshold_grid_size,
        max_null_report_probability=config.training.selection_max_null_report_probability,
        null_report_weight=config.training.selection_null_report_weight,
        config=config,
        lambda_cc=lambda_cc,
        activity_target_weight_override=activity_target_weight_override,
    )
    thresholds = _candidate_shortlist(thresholds, anchor=anchor_threshold)
    return _select_baseline_gate_payload(
        model,
        cached_batches,
        device=device,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
        config=config,
        gate_mode="received_power",
        candidates=thresholds,
        prefer_higher_parameter=False,
        seed=seed,
        activity_target_weight_override=activity_target_weight_override,
        search_logger=search_logger,
    )

def _select_dynamic_threshold_validation_payload(
    model: nn.Module,
    cached_batches: list[dict[str, Any]],
    *,
    device: torch.device,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
    seed: int,
    activity_target_weight_override: float | None = None,
    search_logger: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Select one drift threshold using full validation metrics."""

    thresholds = _latent_drift_threshold_candidates(
        cached_batches,
        grid_size=config.model.trigger.threshold_grid_size,
    )
    latent_sequences, mask_sequences = _cached_latent_sequences(cached_batches)
    anchor_threshold = _calibrate_dynamic_threshold(
        latent_sequences=latent_sequences,
        mask_sequences=mask_sequences,
        target_budget=target_budget,
        grid_size=config.model.trigger.threshold_grid_size,
        max_null_report_probability=config.training.selection_max_null_report_probability,
        null_report_weight=config.training.selection_null_report_weight,
        config=config,
        lambda_cc=lambda_cc,
        activity_target_weight_override=activity_target_weight_override,
    )
    thresholds = _candidate_shortlist(thresholds, anchor=anchor_threshold)
    return _select_baseline_gate_payload(
        model,
        cached_batches,
        device=device,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
        config=config,
        gate_mode="latent_drift",
        candidates=thresholds,
        prefer_higher_parameter=False,
        seed=seed,
        activity_target_weight_override=activity_target_weight_override,
        search_logger=search_logger,
    )

def _gather_split_bundle(
    trajectory_ids: list[str],
    batch: dict[str, Any],
    outputs: Any,
    localization_dim: int,
    chart_dim: int,
    chart_representation: str = "head",
) -> dict[str, Any]:
    """Collect per-sample predictions, chart embeddings, and activity into arrays."""

    batch_size = len(trajectory_ids)
    per_sample = {
        "trajectory_id": [],
        "time": [],
        "prediction": [],
        "position": [],
        "chart": [],
        "activity": [],
        "probability": [],
    }

    for batch_index in range(batch_size):
        length = int(batch["lengths"][batch_index].item())
        time = batch["time"][batch_index, :length].detach().cpu().numpy()
        prediction = outputs.position[batch_index, :length].detach().cpu().numpy()
        position = batch["positions"][batch_index, :length, :localization_dim].detach().cpu().numpy()
        if chart_representation == "pooled":
            chart_tensor = outputs.pooled[batch_index, :length, :chart_dim]
        elif chart_representation == "pooled_full":
            chart_tensor = outputs.pooled[batch_index, :length, :chart_dim]
        elif chart_representation == "head":
            chart_tensor = outputs.chart[batch_index, :length]
        else:
            raise KeyError(f"Unsupported chart representation {chart_representation}.")
        chart = chart_tensor.detach().cpu().numpy()
        activity = outputs.report_actions[batch_index, :length].detach().cpu().numpy()
        probability = outputs.report_probabilities[batch_index, :length].detach().cpu().numpy()

        # Avoid evaluating excluded timesteps, such as overlapping context windows.
        eval_mask = batch["evaluation_mask"][batch_index, :length].detach().cpu().numpy().astype(bool)

        per_sample["trajectory_id"].extend([trajectory_ids[batch_index]] * int(np.sum(eval_mask)))
        per_sample["time"].append(time[eval_mask])
        per_sample["prediction"].append(prediction[eval_mask])
        per_sample["position"].append(position[eval_mask])
        per_sample["chart"].append(chart[eval_mask])
        per_sample["activity"].append(activity[eval_mask])
        per_sample["probability"].append(probability[eval_mask])

    return {
        "trajectory_id": np.asarray(per_sample["trajectory_id"], dtype=object),
        "time": np.concatenate(per_sample["time"], axis=0) if per_sample["time"] else np.empty((0,), dtype=np.float32),
        "prediction": np.concatenate(per_sample["prediction"], axis=0)
        if per_sample["prediction"]
        else np.empty((0, localization_dim), dtype=np.float32),
        "position": np.concatenate(per_sample["position"], axis=0)
        if per_sample["position"]
        else np.empty((0, localization_dim), dtype=np.float32),
        "chart": np.concatenate(per_sample["chart"], axis=0)
        if per_sample["chart"]
        else np.empty((0, chart_dim), dtype=np.float32),
        "activity": np.concatenate(per_sample["activity"], axis=0) if per_sample["activity"] else np.empty((0, NUM_ARRAYS), dtype=np.float32),
        "probability": np.concatenate(per_sample["probability"], axis=0) if per_sample["probability"] else np.empty((0, NUM_ARRAYS), dtype=np.float32),
    }

def _empty_bundle(localization_dim: int, chart_dim: int) -> dict[str, Any]:
    """Create an empty bundle with the same field layout as evaluation outputs."""

    return {
        "trajectory_id": np.empty((0,), dtype=object),
        "time": np.empty((0,), dtype=np.float32),
        "prediction": np.empty((0, localization_dim), dtype=np.float32),
        "position": np.empty((0, localization_dim), dtype=np.float32),
        "chart": np.empty((0, chart_dim), dtype=np.float32),
        "activity": np.empty((0, NUM_ARRAYS), dtype=np.float32),
        "probability": np.empty((0, NUM_ARRAYS), dtype=np.float32),
    }

def _summarize_bundle(bundle: dict[str, Any], target_budget: int, evaluation_config: Any) -> dict[str, Any]:
    """Compute all evaluation metrics for one merged prediction bundle."""

    localization = summarize_localization(bundle["prediction"], bundle["position"])
    activity = summarize_activity(
        bundle["activity"],
        target_budget,
        lower_margin=evaluation_config.activity_band_lower_margin,
        upper_margin=evaluation_config.activity_band_upper_margin,
    )
    null_errors = conditional_null_report_errors(
        bundle["prediction"],
        bundle["position"],
        bundle["activity"],
    )
    geometry = {
        f"trustworthiness_{k}": trustworthiness(bundle["position"], bundle["chart"], k)
        for k in evaluation_config.trustworthiness_neighbors
    }
    geometry.update(
        {
            f"continuity_{k}": continuity(bundle["position"], bundle["chart"], k)
            for k in evaluation_config.continuity_neighbors
        }
    )
    geometry["kruskal_stress"] = kruskal_stress(bundle["position"], bundle["chart"])
    spatial_activity = spatial_grid_statistics(
        positions=bundle["position"],
        values=np.sum(bundle["activity"], axis=-1),
        grid_size=evaluation_config.spatial_grid_size,
    )
    spatial_error = spatial_grid_statistics(
        positions=bundle["position"],
        values=np.linalg.norm(bundle["prediction"] - bundle["position"], axis=-1),
        grid_size=evaluation_config.spatial_grid_size,
    )
    return {
        "localization": asdict(localization),
        "activity": activity,
        "null_report": null_errors,
        "geometry": geometry,
        "spatial_activity": spatial_activity,
        "spatial_error": spatial_error,
    }

############################# TRAINING FUNCTIONS ###########################

def _train_epoch_dense(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Adam,
    config: ExperimentConfig,
    device: torch.device,
    lambda_cc: float,
    unlabeled_loader: DataLoader | None = None,
) -> float:
    """Run one dense-model training epoch and return the mean loss."""

    model.train()
    epoch_losses = []

    use_unlabeled_auxiliary = (
        unlabeled_loader is not None
        and lambda_cc > 0.0
        and config.training.unlabeled_auxiliary_batch_ratio > 0.0
        and config.training.unlabeled_auxiliary_chart_weight > 0.0
    )
    unlabeled_iterator = iter(unlabeled_loader) if use_unlabeled_auxiliary else None
    unlabeled_budget = 0.0

    def _train_on_batch(batch: dict[str, Any], chart_weight: float) -> float:
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if isinstance(model, EdgeTriggeredLocalizationSystem):
            outputs = model(
                features=batch["features"],
                stochastic_gate=False,
                csi_complex=batch["csi_complex"],
            )
        else:
            active = _full_activity_mask(batch)
            outputs = model(
                features=batch["features"],
                external_probabilities=active,
                external_actions=active,
            )
        loc = localization_mse_loss(
            predictions=outputs.position,
            targets=_target_positions(batch, config.model.localization_dim),
            label_mask=batch["visible_label_mask"],
            sequence_mask=batch["sequence_mask"],
        )
        cc = channel_chart_contrastive_loss(
            chart_embeddings=outputs.chart,
            teacher_neighbors=batch["teacher_neighbors"],
            teacher_distances=batch["teacher_distances"],
            sequence_mask=batch["sequence_mask"],
            tau=config.training.tau,
            sigma_cc=config.training.sigma_cc,
        )
        loss = loc + (lambda_cc * chart_weight) * cc
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.clip_grad_norm)
        optimizer.step()
        return float(loss.item())

    for batch in loader:
        epoch_losses.append(_train_on_batch(batch, chart_weight=1.0))
        if unlabeled_iterator is None:
            continue
        unlabeled_budget += config.training.unlabeled_auxiliary_batch_ratio
        while unlabeled_budget >= 1.0:
            try:
                unlabeled_batch = next(unlabeled_iterator)
            except StopIteration:
                unlabeled_iterator = None
                break
            epoch_losses.append(
                _train_on_batch(
                    unlabeled_batch,
                    chart_weight=config.training.unlabeled_auxiliary_chart_weight,
                )
            )
            unlabeled_budget -= 1.0
    return float(np.mean(epoch_losses)) if epoch_losses else 0.0

def _train_epoch_sparse(
    model: EdgeTriggeredLocalizationSystem,
    loader: DataLoader,
    optimizer: Adam,
    config: ExperimentConfig,
    device: torch.device,
    budget: int,
    epoch: int,
    lambda_cc: float,
    freeze_encoder: bool,
    underuse_weight: float,
    unlabeled_loader: DataLoader | None = None,
    dense_teacher: EdgeTriggeredLocalizationSystem | None = None,
    activity_band_lower_margin: float = 0.5,
    activity_band_upper_margin: float = 0.25,
    mean_activity_upper_bound: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Run one sparse ETDI training epoch with distillation, activity, and null penalties."""

    model.train()
    if freeze_encoder:
        model.encoder.eval()
    epoch_losses = []
    localization_losses = []
    channel_chart_losses = []
    band_penalties = []
    null_penalties = []
    expected_activities = []
    activity_cap_violations = []
    underuse_gaps = []
    overuse_gaps = []
    null_probabilities = []
    auxiliary_steps = 0.0
    pooled_distill_losses = []
    chart_distill_losses = []
    position_distill_losses = []
    total_distill_losses = []

    use_unlabeled_auxiliary = (
        unlabeled_loader is not None
        and lambda_cc > 0.0
        and config.training.unlabeled_auxiliary_batch_ratio > 0.0
        and config.training.unlabeled_auxiliary_chart_weight > 0.0
    )
    unlabeled_iterator = iter(unlabeled_loader) if use_unlabeled_auxiliary else None
    unlabeled_budget = 0.0
    labeled_state_cache: dict[str, dict[str, Tensor]] = {}
    unlabeled_state_cache: dict[str, dict[str, Tensor]] = {}

    def _train_on_batch(
        batch: dict[str, Any],
        state_cache: dict[str, dict[str, Tensor]],
        chart_weight: float,
        is_auxiliary: bool,
    ) -> None:
        nonlocal auxiliary_steps
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        initial_trigger_state = _build_trigger_initial_state(model, batch, device, state_cache)
        outputs = model(
            features=batch["features"],
            stochastic_gate=True,
            csi_complex=batch["csi_complex"],
            initial_trigger_state=initial_trigger_state,
        )
        if dense_teacher is not None:
            with torch.no_grad():
                teacher_outputs = dense_teacher(
                    features=batch["features"],
                    stochastic_gate=False,
                    csi_complex=batch["csi_complex"],
                )
            distill = _dense_teacher_distillation_losses(
                student_outputs=outputs,
                teacher_outputs=teacher_outputs,
                batch=batch,
                config=config,
                lambda_cc=lambda_cc,
                weight_scale=chart_weight,
            )
        else:
            zero = outputs.position.new_zeros(())
            distill = {"pooled": zero, "chart": zero, "position": zero, "total": zero}
        loc = localization_mse_loss(
            predictions=outputs.position,
            targets=_target_positions(batch, config.model.localization_dim),
            label_mask=batch["visible_label_mask"],
            sequence_mask=batch["sequence_mask"],
        )
        cc = channel_chart_contrastive_loss(
            chart_embeddings=outputs.chart,
            teacher_neighbors=batch["teacher_neighbors"],
            teacher_distances=batch["teacher_distances"],
            sequence_mask=batch["sequence_mask"],
            tau=config.training.tau,
            sigma_cc=config.training.sigma_cc,
        )
        band_penalty, mean_activity, underuse_gap, overuse_gap = activity_band_penalty(
            report_probabilities=outputs.report_probabilities,
            sequence_mask=batch["sequence_mask"],
            target_budget=budget,
            lower_margin=activity_band_lower_margin,
            upper_margin=activity_band_upper_margin,
            underuse_weight=underuse_weight,
            overuse_weight=config.training.activity_overuse_weight,
            mean_activity_upper_bound=mean_activity_upper_bound,
        )
        activity_cap_violation = outputs.position.new_tensor(
            _sparse_activity_cap_violation(float(mean_activity.item()), budget, config, lambda_cc)
        )
        null_penalty_value, mean_null_probability = null_report_penalty(
            report_probabilities=outputs.report_probabilities,
            sequence_mask=batch["sequence_mask"],
        )
        loss = (
            loc
            + (lambda_cc * chart_weight) * cc
            + distill["total"]
            + config.training.activity_band_weight * band_penalty
            + config.training.null_report_penalty_weight * null_penalty_value
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.clip_grad_norm)
        optimizer.step()
        _update_trigger_state_cache(batch, outputs.final_trigger_state, state_cache)
        epoch_losses.append(float(loss.item()))
        localization_losses.append(float(loc.item()))
        channel_chart_losses.append(float(cc.item()))
        band_penalties.append(float(band_penalty.item()))
        null_penalties.append(float(null_penalty_value.item()))
        expected_activities.append(float(mean_activity.item()))
        activity_cap_violations.append(float(activity_cap_violation.item()))
        underuse_gaps.append(float(underuse_gap.item()))
        overuse_gaps.append(float(overuse_gap.item()))
        null_probabilities.append(float(mean_null_probability.item()))
        pooled_distill_losses.append(float(distill["pooled"].item()))
        chart_distill_losses.append(float(distill["chart"].item()))
        position_distill_losses.append(float(distill["position"].item()))
        total_distill_losses.append(float(distill["total"].item()))
        if is_auxiliary:
            auxiliary_steps += 1.0

    for batch in loader:
        _train_on_batch(batch, labeled_state_cache, chart_weight=1.0, is_auxiliary=False)
        if unlabeled_iterator is None:
            continue
        unlabeled_budget += config.training.unlabeled_auxiliary_batch_ratio
        while unlabeled_budget >= 1.0:
            try:
                unlabeled_batch = next(unlabeled_iterator)
            except StopIteration:
                unlabeled_iterator = None
                break
            _train_on_batch(
                unlabeled_batch,
                unlabeled_state_cache,
                chart_weight=config.training.unlabeled_auxiliary_chart_weight,
                is_auxiliary=True,
            )
            unlabeled_budget -= 1.0
    return (
        float(np.mean(epoch_losses)) if epoch_losses else 0.0,
        {
            "train_localization_loss": float(np.mean(localization_losses)) if localization_losses else 0.0,
            "train_channel_chart_loss": float(np.mean(channel_chart_losses)) if channel_chart_losses else 0.0,
            "train_activity_band_penalty": float(np.mean(band_penalties)) if band_penalties else 0.0,
            "train_null_report_penalty": float(np.mean(null_penalties)) if null_penalties else 0.0,
            "train_expected_activity": float(np.mean(expected_activities)) if expected_activities else 0.0,
            "train_activity_cap_violation": float(np.mean(activity_cap_violations))
            if activity_cap_violations
            else 0.0,
            "train_underuse_gap": float(np.mean(underuse_gaps)) if underuse_gaps else 0.0,
            "train_overuse_gap": float(np.mean(overuse_gaps)) if overuse_gaps else 0.0,
            "train_null_report_probability": float(np.mean(null_probabilities)) if null_probabilities else 0.0,
            "train_teacher_pooled_distill": float(np.mean(pooled_distill_losses)) if pooled_distill_losses else 0.0,
            "train_teacher_chart_distill": float(np.mean(chart_distill_losses)) if chart_distill_losses else 0.0,
            "train_teacher_position_distill": float(np.mean(position_distill_losses)) if position_distill_losses else 0.0,
            "train_teacher_total_distill": float(np.mean(total_distill_losses)) if total_distill_losses else 0.0,
            "train_unlabeled_auxiliary_steps": auxiliary_steps,
            "train_encoder_frozen": float(freeze_encoder),
            "train_fusion_frozen": 0.0,
            "train_backbone_frozen": 0.0,
        },
    )

@torch.no_grad()
def _evaluate_etdi_model(
    model: EdgeTriggeredLocalizationSystem,
    loader: DataLoader,
    device: torch.device,
    target_budget: int,
    threshold: float,
    config: ExperimentConfig,
    collect_bundle: bool = True,
    chart_representation: str = "head",
) -> dict[str, Any]:
    """Evaluate a sparse ETDI model with a fixed deployment threshold."""

    model.eval()
    bundles = []
    metrics_only: list[dict[str, Any]] = []
    state_cache: dict[str, dict[str, Tensor]] = {}
    geometry_dim = _geometry_representation_dim(config, chart_representation)
    for batch in loader:
        batch = _move_batch(batch, device)
        initial_trigger_state = _build_trigger_initial_state(model, batch, device, state_cache)
        outputs = model(
            features=batch["features"],
            stochastic_gate=False,
            threshold=threshold,
            csi_complex=batch["csi_complex"],
            initial_trigger_state=initial_trigger_state,
        )
        _update_trigger_state_cache(batch, outputs.final_trigger_state, state_cache)
        if collect_bundle:
            bundles.append(
                _gather_split_bundle(
                    batch["trajectory_ids"],
                    batch,
                    outputs,
                    localization_dim=config.model.localization_dim,
                    chart_dim=geometry_dim,
                    chart_representation=chart_representation,
                )
            )
        else:
            bundle = _gather_split_bundle(
                batch["trajectory_ids"],
                batch,
                outputs,
                localization_dim=config.model.localization_dim,
                chart_dim=geometry_dim,
                chart_representation=chart_representation,
            )
            metrics_only.append(_summarize_bundle(bundle, target_budget, config.evaluation))
    if collect_bundle:
        merged = _merge_bundles(bundles)
        metrics = _summarize_bundle(merged, target_budget, config.evaluation)
    else:
        merged = _empty_bundle(config.model.localization_dim, geometry_dim)
        metrics = _average_metric_dicts(metrics_only)
    return {
        "threshold": threshold,
        "bundle": merged,
        "metrics": metrics,
    }

@torch.no_grad()
def _cache_etdi_latent_batches(
    model: EdgeTriggeredLocalizationSystem,
    loader: DataLoader,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Cache encoder latents and batch metadata for repeated exact threshold evaluation."""

    model.eval()
    cached_batches: list[dict[str, Any]] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        latents = model.encoder(batch["features"]).detach().cpu()
        cached_batches.append(
            {
                "trajectory_ids": list(batch["trajectory_ids"]),
                "window_starts": batch["window_starts"].detach().cpu(),
                "lengths": batch["lengths"].detach().cpu(),
                "time": batch["time"].detach().cpu(),
                "positions": batch["positions"].detach().cpu(),
                "sequence_mask": batch["sequence_mask"].detach().cpu(),
                "evaluation_mask": batch["evaluation_mask"].detach().cpu(),
                "latents": latents,
            }
        )
    return cached_batches

@torch.no_grad()
def _evaluate_etdi_cached_latents(
    model: EdgeTriggeredLocalizationSystem,
    cached_batches: list[dict[str, Any]],
    device: torch.device,
    target_budget: int,
    threshold: float,
    config: ExperimentConfig,
    collect_bundle: bool = False,
    chart_representation: str = "head",
) -> dict[str, Any]:
    """Evaluate ETDI exactly for one threshold while reusing cached encoder latents."""

    model.eval()
    bundles = []
    metrics_only: list[dict[str, Any]] = []
    state_cache: dict[str, dict[str, Tensor]] = {}

    for cached_batch in cached_batches:
        batch = _move_batch(cached_batch, device)
        latents = batch["latents"]
        if model.trigger is None:
            probabilities = torch.ones(latents.shape[:-1], device=device, dtype=latents.dtype)
            actions = probabilities
            trigger_aux: dict[str, Tensor] = {}
            final_trigger_state: dict[str, Tensor] = {}
        else:
            initial_trigger_state = _build_trigger_initial_state(model, batch, device, state_cache)
            probabilities, actions, trigger_aux, final_trigger_state = model.trigger(
                latents=latents,
                stochastic=False,
                threshold=threshold,
                initial_state=initial_trigger_state,
            )
        outputs = model.forward_from_latents(
            latents=latents,
            report_probabilities=probabilities,
            report_actions=actions,
            trigger_aux=trigger_aux,
            final_trigger_state=final_trigger_state,
        )
        _update_trigger_state_cache(batch, outputs.final_trigger_state, state_cache)
        if collect_bundle:
            bundles.append(
                _gather_split_bundle(
                    batch["trajectory_ids"],
                    batch,
                    outputs,
                    localization_dim=config.model.localization_dim,
                    chart_dim=config.model.chart_dim,
                    chart_representation=chart_representation,
                )
            )
        else:
            bundle = _gather_split_bundle(
                batch["trajectory_ids"],
                batch,
                outputs,
                localization_dim=config.model.localization_dim,
                chart_dim=config.model.chart_dim,
                chart_representation=chart_representation,
            )
            metrics_only.append(_summarize_bundle(bundle, target_budget, config.evaluation))

    if collect_bundle:
        merged = _merge_bundles(bundles)
        metrics = _summarize_bundle(merged, target_budget, config.evaluation)
    else:
        merged = _empty_bundle(config.model.localization_dim, config.model.chart_dim)
        metrics = _average_metric_dicts(metrics_only)
    return {
        "threshold": threshold,
        "bundle": merged,
        "metrics": metrics,
    }

@torch.no_grad()
def _calibrate_etdi_threshold(
    model: EdgeTriggeredLocalizationSystem,
    loader: DataLoader,
    device: torch.device,
    target_budget: int,
    lambda_cc: float,
    config: ExperimentConfig,
    chart_representation: str = "head",
    geometry_aware: bool = True,
    activity_target_weight_override: float | None = None,
    budget_band_enforcement: bool = False,
    activity_band_bounds: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Select the best validation threshold under an activity cap and null-report cap."""

    cached_batches = _cache_etdi_latent_batches(model, loader, device)
    thresholds = _threshold_independent_etdi_candidates(
        model,
        cached_batches,
        device,
        target_budget=target_budget,
        lambda_cc=lambda_cc,
        config=config,
    )
    best_feasible_key: tuple[float, float, float, float] | None = None
    best_feasible_payload: dict[str, Any] | None = None
    best_fallback_key: tuple[float, ...] | None = None
    best_fallback_payload: dict[str, Any] | None = None

    for threshold in thresholds:
        payload = _evaluate_etdi_cached_latents(
            model=model,
            cached_batches=cached_batches,
            device=device,
            target_budget=target_budget,
            threshold=float(threshold),
            config=config,
            collect_bundle=False,
            chart_representation=chart_representation,
        )
        metrics = payload["metrics"]
        scores = _selection_scores_from_metrics(
            metrics,
            config,
            geometry_aware=geometry_aware,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
            activity_target_weight_override=activity_target_weight_override,
        )
        mean_error = scores["selection_error"]
        mean_activity = scores["selection_activity"]
        band_violation = _activity_band_violation(
            mean_activity,
            target_budget,
            config,
            activity_band_bounds=activity_band_bounds,
        )
        over_band_flag = (
            1.0
            if _activity_band_overuse_violation(
                mean_activity,
                target_budget,
                config,
                activity_band_bounds=activity_band_bounds,
            )
            > 1e-8
            else 0.0
        )
        over_target_flag = 1.0 if mean_activity > float(target_budget) + 1e-8 else 0.0
        budget_violation, null_probability, null_violation = _activity_constraint_penalties(
            metrics,
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
        if budget_band_enforcement:
            feasible = band_violation <= 1e-8 and null_violation <= 1e-8
        else:
            feasible = budget_violation <= 1e-8 and null_violation <= 1e-8
        if feasible:
            if budget_band_enforcement:
                feasible_key = (
                    scores["selection_activity_target_deviation"],
                    over_target_flag,
                    scores["calibration_score"],
                    mean_error,
                    null_probability,
                    -float(threshold),
                )
            else:
                feasible_key = (
                    scores["calibration_score"],
                    mean_error,
                    null_probability,
                    -mean_activity,
                    float(threshold),
                )
            if best_feasible_key is None or feasible_key < best_feasible_key:
                best_feasible_key = feasible_key
                best_feasible_payload = payload
        weighted_budget_violation = _weighted_selection_budget_penalty(
            0.0,
            scores["selection_activity_cap_violation"],
            scores["selection_activity_floor_violation"],
            config,
            target_budget=target_budget,
            lambda_cc=lambda_cc,
        )
        if _uses_lambda0_full_budget_overrides(target_budget, lambda_cc):
            dense_collapse_flag = 1 if scores["selection_activity_cap_violation"] > 1e-8 else 0
            underuse_flag = 1 if scores["selection_activity_floor_violation"] > 1e-8 else 0
            fallback_key = (
                dense_collapse_flag,
                underuse_flag,
                weighted_budget_violation,
                null_violation,
                scores["calibration_score"]
                + weighted_budget_violation
                + config.training.selection_null_report_weight * null_violation,
                mean_error,
                -float(threshold),
            )
        else:
            if budget_band_enforcement:
                fallback_key = (
                    float(band_violation),
                    over_band_flag,
                    null_violation,
                    scores["selection_activity_target_deviation"],
                    over_target_flag,
                    scores["calibration_score"],
                    mean_error,
                    -float(threshold),
                )
            else:
                fallback_key = (
                    scores["calibration_score"]
                    + weighted_budget_violation
                    + config.training.selection_null_report_weight * null_violation,
                    budget_violation,
                    null_violation,
                    mean_error,
                    float(threshold),
                )
        if best_fallback_key is None or fallback_key < best_fallback_key:
            best_fallback_key = fallback_key
            best_fallback_payload = payload

    if best_feasible_payload is not None:
        return best_feasible_payload
    if best_fallback_payload is None:
        raise RuntimeError("Failed to calibrate any ETDI threshold candidate.")
    return best_fallback_payload

@torch.no_grad()
def _evaluate_dense_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_budget: int,
    config: ExperimentConfig,
    gate_mode: str,
    threshold: float | None = None,
    random_probability: float | None = None,
    seed: int = 7,
    collect_bundle: bool = True,
    chart_representation: str = "head",
) -> dict[str, Any]:
    """Evaluate a dense backbone under one of the baseline gating policies."""

    model.eval()
    rng = np.random.default_rng(seed)
    bundles = []
    metrics_only: list[dict[str, Any]] = []
    drift_state_cache: dict[str, Tensor] = {}

    for batch in loader:
        batch = _move_batch(batch, device)
        if isinstance(model, EdgeTriggeredLocalizationSystem):
            latents = model.encoder(batch["features"])
            fusion_fn = model.forward_from_latents
        else:
            latents = model.projector(batch["features"])
            fusion_fn = model.forward_from_latents

        if gate_mode == "dense":
            actions = torch.ones(latents.shape[:-1], device=device, dtype=latents.dtype)
            probabilities = actions
        elif gate_mode == "uniform_random":
            probability_value = (
                float(random_probability)
                if random_probability is not None
                else target_budget / float(latents.shape[2])
            )
            probability_value = min(max(probability_value, 0.0), 1.0)
            probabilities = torch.full(latents.shape[:-1], probability_value, device=device, dtype=latents.dtype)
            random_values = rng.random(size=probabilities.shape)
            actions = torch.from_numpy((random_values < probability_value).astype(np.float32)).to(device)
        elif gate_mode == "received_power":
            scores = _received_power_scores(batch)
            actions = (scores >= float(threshold)).to(latents.dtype)
            probabilities = actions
        elif gate_mode == "latent_drift":
            initial_last_report = torch.zeros(
                latents.shape[0],
                latents.shape[2],
                latents.shape[3],
                device=device,
                dtype=latents.dtype,
            )
            window_starts = batch["window_starts"].detach().cpu().tolist()
            for batch_index, (trajectory_id, window_start) in enumerate(
                zip(batch["trajectory_ids"], window_starts)
            ):
                if window_start > 0 and trajectory_id in drift_state_cache:
                    initial_last_report[batch_index] = drift_state_cache[trajectory_id].to(device)
            _, actions, final_last_report = _simulate_drift_actions(
                latents,
                float(threshold),
                initial_last_report=initial_last_report,
            )
            for batch_index, trajectory_id in enumerate(batch["trajectory_ids"]):
                drift_state_cache[trajectory_id] = final_last_report[batch_index].detach()
            probabilities = actions
        else:
            raise KeyError(f"Unsupported gate mode {gate_mode}.")

        outputs = fusion_fn(
            latents=latents,
            report_probabilities=probabilities,
            report_actions=actions,
        )
        if collect_bundle:
            bundles.append(
                _gather_split_bundle(
                    batch["trajectory_ids"],
                    batch,
                    outputs,
                    localization_dim=config.model.localization_dim,
                    chart_dim=config.model.chart_dim,
                    chart_representation=chart_representation,
                )
            )
        else:
            bundle = _gather_split_bundle(
                batch["trajectory_ids"],
                batch,
                outputs,
                localization_dim=config.model.localization_dim,
                chart_dim=config.model.chart_dim,
                chart_representation=chart_representation,
            )
            metrics_only.append(_summarize_bundle(bundle, target_budget, config.evaluation))

    if collect_bundle:
        merged = _merge_bundles(bundles)
        metrics = _summarize_bundle(merged, target_budget, config.evaluation)
    else:
        merged = _empty_bundle(config.model.localization_dim, config.model.chart_dim)
        metrics = _average_metric_dicts(metrics_only)
    return {
        "threshold": threshold,
        "random_probability": random_probability,
        "bundle": merged,
        "metrics": metrics,
    }

def _merge_bundles(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """Concatenate multiple evaluation bundles into one split-wide bundle."""

    if not bundles:
        raise ValueError("Cannot merge an empty list of bundles.")
    return {
        "trajectory_id": np.concatenate([bundle["trajectory_id"] for bundle in bundles], axis=0),
        "time": np.concatenate([bundle["time"] for bundle in bundles], axis=0),
        "prediction": np.concatenate([bundle["prediction"] for bundle in bundles], axis=0),
        "position": np.concatenate([bundle["position"] for bundle in bundles], axis=0),
        "chart": np.concatenate([bundle["chart"] for bundle in bundles], axis=0),
        "activity": np.concatenate([bundle["activity"] for bundle in bundles], axis=0),
        "probability": np.concatenate([bundle["probability"] for bundle in bundles], axis=0),
    }

def _average_metric_dicts(metrics_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Average batchwise metric summaries when full bundles are not retained."""

    if not metrics_list:
        return {
            "localization": {"mean_error": float("nan"), "median_error": float("nan"), "p90_error": float("nan")},
            "activity": {
                "mean_activity": float("nan"),
                "std_activity": float("nan"),
                "budget_gap": float("nan"),
                "budget_excess": float("nan"),
                "budget_slack": float("nan"),
                "null_report_probability": float("nan"),
                "under_budget_probability": float("nan"),
                "over_budget_probability": float("nan"),
                "within_band_probability": float("nan"),
                "mean_undershoot": float("nan"),
                "mean_overshoot": float("nan"),
            },
            "null_report": {"mean_error_null": None, "mean_error_non_null": None},
            "geometry": {},
            "spatial_activity": {},
            "spatial_error": {},
        }
    keys = metrics_list[0]["geometry"].keys()
    return {
        "localization": {
            key: float(np.mean([entry["localization"][key] for entry in metrics_list]))
            for key in metrics_list[0]["localization"].keys()
        },
        "activity": {
            key: float(np.mean([entry["activity"][key] for entry in metrics_list]))
            for key in metrics_list[0]["activity"].keys()
        },
        "null_report": {
            key: None
            if not any(entry["null_report"][key] is not None for entry in metrics_list)
            else float(np.mean([entry["null_report"][key] for entry in metrics_list if entry["null_report"][key] is not None]))
            for key in metrics_list[0]["null_report"].keys()
        },
        "geometry": {
            key: float(np.mean([entry["geometry"][key] for entry in metrics_list]))
            for key in keys
        },
        "spatial_activity": {},
        "spatial_error": {},
    }

def _save_bundle(output_dir: Path, split: str, payload: dict[str, Any], tag: str | None = None) -> None:
    """Persist an evaluation bundle and its derived metrics for one split."""

    bundle = payload["bundle"]
    base_name = split if tag is None else f"{split}_{tag}"
    np.savez_compressed(
        output_dir / f"{base_name}_bundle.npz",
        trajectory_id=bundle["trajectory_id"],
        time=bundle["time"],
        prediction=bundle["prediction"],
        position=bundle["position"],
        chart=bundle["chart"],
        activity=bundle["activity"],
        probability=bundle["probability"],
    )
    save_json(output_dir / f"{base_name}_metrics.json", payload["metrics"])

def _train_dense_reference_model(
    model: nn.Module,
    dataloaders: dict[str, DataLoader],
    config: ExperimentConfig,
    device: torch.device,
    lambda_cc: float,
    tracker: MetricTracker | None = None,
    eval_target_budget: int = NUM_ARRAYS,
    eval_gate_mode: str = "dense",
    output_dir: Path | None = None,
    resume_requested: bool = False,
) -> nn.Module:
    """Train a dense localization backbone and keep the best evaluated checkpoint."""

    resume_state = _load_resume_state(output_dir, expected_kind="dense", resume_requested=resume_requested)
    if resume_state is not None:
        model.load_state_dict(resume_state["model_state"])
    optimizer = Adam(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.training.dense_scheduler_factor,
        patience=config.training.dense_scheduler_patience,
        min_lr=config.training.dense_scheduler_min_lr,
    )
    best_state = deepcopy(model.state_dict())
    best_score = float("inf")
    patience = 0
    start_epoch = 1
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state"])
        _move_optimizer_state_to_device(optimizer, device)
        scheduler.load_state_dict(resume_state["scheduler_state"])
        best_state = resume_state["best_state"]
        best_score = float(resume_state["best_score"])
        patience = int(resume_state["patience"])
        start_epoch = int(resume_state["last_epoch"]) + 1
    tqdm = get_tqdm()
    selection_split = _selection_split_name(dataloaders)
    use_early_stopping = selection_split == "val"
    train_loader = dataloaders.get("train_dense", dataloaders["train"])
    unlabeled_train_loader = dataloaders.get("train_dense_unlabeled")

    for epoch in tqdm(range(start_epoch, config.training.dense_epochs + 1), desc="Training dense model", leave=False):
        _set_loader_epoch(train_loader, epoch)
        if unlabeled_train_loader is not None:
            _set_loader_epoch(unlabeled_train_loader, epoch)
        train_loss = _train_epoch_dense(
            model,
            train_loader,
            optimizer,
            config,
            device,
            lambda_cc=lambda_cc,
            unlabeled_loader=unlabeled_train_loader,
        )
        if epoch % config.tracking.eval_every_epochs == 0:
            selection_payload = _evaluate_dense_model(
                model=model,
                loader=dataloaders[selection_split],
                device=device,
                target_budget=eval_target_budget,
                config=config,
                gate_mode=eval_gate_mode,
                collect_bundle=False,
            )
            if tracker is not None:
                metric_prefix = "val" if selection_split == "val" else "selection"
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_learning_rate": float(optimizer.param_groups[0]["lr"]),
                    f"{metric_prefix}_mean_error": selection_payload["metrics"]["localization"]["mean_error"],
                    f"{metric_prefix}_budget_gap": selection_payload["metrics"]["activity"]["budget_gap"],
                    f"{metric_prefix}_mean_activity": selection_payload["metrics"]["activity"]["mean_activity"],
                }
                if config.tracking.evaluate_test_split:
                    test_payload = _evaluate_dense_model(
                        model=model,
                        loader=dataloaders["test"],
                        device=device,
                        target_budget=eval_target_budget,
                        config=config,
                        gate_mode=eval_gate_mode,
                        collect_bundle=False,
                    )
                    row["test_mean_error"] = test_payload["metrics"]["localization"]["mean_error"]
                    row["test_budget_gap"] = test_payload["metrics"]["activity"]["budget_gap"]
                tracker.log(row)
            selection_score = (
                selection_payload["metrics"]["localization"]["mean_error"]
                + selection_payload["metrics"]["activity"]["budget_gap"]
            )
            scheduler.step(selection_score)
            if selection_score < best_score:
                best_score = selection_score
                best_state = deepcopy(model.state_dict())
                patience = 0
            elif use_early_stopping:
                patience += 1
                if patience >= config.training.dense_early_stopping_patience:
                    break
        if output_dir is not None:
            _atomic_torch_save(
                {
                    "kind": "dense",
                    "last_epoch": epoch,
                    "model_state": _to_cpu_payload(model.state_dict()),
                    "optimizer_state": _to_cpu_payload(optimizer.state_dict()),
                    "scheduler_state": _to_cpu_payload(scheduler.state_dict()),
                    "best_state": _to_cpu_payload(best_state),
                    "best_score": float(best_score),
                    "patience": int(patience),
                },
                _training_state_path(output_dir),
            )

    model.load_state_dict(best_state)
    return model

def _get_or_train_dense_warm_start(
    config: ExperimentConfig,
    dataloaders: dict[str, DataLoader],
    device: torch.device,
    seed: int,
    lambda_cc: float,
    resume_requested: bool = False,
    cache_family: str = "dense_warm_start",
    cache_role: str = "dense_warm_start_cache",
    run_name_prefix: str = "dense-warm-start",
) -> EdgeTriggeredLocalizationSystem:
    """Load a cached dense backbone or train one for sparse ETDI warm-starting."""

    checkpoint_path = _dense_warm_start_checkpoint_path(config, seed, lambda_cc, cache_family=cache_family)
    cache_dir = _dense_warm_start_cache_dir(config, seed, lambda_cc, cache_family=cache_family)
    dense_cache_resume_requested = resume_requested and _training_state_path(cache_dir).exists()

    while True:
        cached = _load_dense_warm_start_checkpoint(config, seed, lambda_cc, device, cache_family=cache_family)
        if cached is not None:
            return cached
        if _try_acquire_dense_warm_start_lock(checkpoint_path):
            try:
                cached = _load_dense_warm_start_checkpoint(
                    config,
                    seed,
                    lambda_cc,
                    device,
                    cache_family=cache_family,
                )
                if cached is not None:
                    return cached

                tracker = MetricTracker(
                    output_dir=cache_dir,
                    tracking_config=config.tracking,
                    run_name=f"{run_name_prefix}-seed{seed}-lambda{lambda_cc}",
                    metadata={
                        "role": cache_role,
                        "seed": seed,
                        "budget": None,
                        "lambda_cc": lambda_cc,
                    },
                    resume=dense_cache_resume_requested,
                )
                model = EdgeTriggeredLocalizationSystem(config.model, num_arrays=NUM_ARRAYS, trigger_name=None).to(device)
                model = _train_dense_reference_model(
                    model,
                    dataloaders,
                    config,
                    device,
                    lambda_cc=lambda_cc,
                    tracker=tracker,
                    eval_target_budget=NUM_ARRAYS,
                    eval_gate_mode="dense",
                    output_dir=cache_dir,
                    resume_requested=dense_cache_resume_requested,
                )
                tracker.close()
                _save_model_checkpoint(model, checkpoint_path)
                return model
            finally:
                _release_dense_warm_start_lock(checkpoint_path)

        cached = _wait_for_dense_warm_start_checkpoint(
            config,
            seed,
            lambda_cc,
            device,
            cache_family=cache_family,
        )
        if cached is not None:
            return cached

def _get_or_train_linear_projection_warm_start(
    config: ExperimentConfig,
    dataloaders: dict[str, DataLoader],
    device: torch.device,
    seed: int,
    lambda_cc: float,
    resume_requested: bool = False,
) -> LinearProjectionLocalizationSystem:
    """Load a cached LP+DT dense backbone or train one with an inter-worker lock."""

    checkpoint_path = _linear_projection_warm_start_checkpoint_path(config, seed, lambda_cc)
    cache_dir = _linear_projection_warm_start_cache_dir(config, seed, lambda_cc)
    cache_resume_requested = resume_requested and _training_state_path(cache_dir).exists()

    while True:
        cached = _load_linear_projection_warm_start_checkpoint(config, seed, lambda_cc, device)
        if cached is not None:
            return cached
        if _try_acquire_dense_warm_start_lock(checkpoint_path):
            try:
                cached = _load_linear_projection_warm_start_checkpoint(config, seed, lambda_cc, device)
                if cached is not None:
                    return cached

                flattened = _fit_pca_from_loader(
                    dataloaders["train"],
                    max_samples=config.training.pca_max_samples,
                    seed=seed,
                )
                mean, components = fit_pca_projection(flattened, config.model.encoder.latent_dim)
                model = LinearProjectionLocalizationSystem(
                    projector=PCAProjector(mean=mean, components=components),
                    fusion_config=config.model.fusion,
                    num_arrays=NUM_ARRAYS,
                    output_dim=config.model.localization_dim,
                    chart_dim=config.model.chart_dim,
                ).to(device)
                tracker = MetricTracker(
                    output_dir=cache_dir,
                    tracking_config=config.tracking,
                    run_name=f"linear-projection-warm-start-seed{seed}-lambda{lambda_cc}",
                    metadata={
                        "role": "linear_projection_warm_start_cache",
                        "seed": seed,
                        "budget": None,
                        "lambda_cc": lambda_cc,
                    },
                    resume=cache_resume_requested,
                )
                model = _train_dense_reference_model(
                    model,
                    dataloaders,
                    config,
                    device,
                    lambda_cc=lambda_cc,
                    tracker=tracker,
                    eval_target_budget=NUM_ARRAYS,
                    eval_gate_mode="dense",
                    output_dir=cache_dir,
                    resume_requested=cache_resume_requested,
                )
                tracker.close()
                _save_linear_projection_warm_start_checkpoint(model, checkpoint_path)
                return model
            finally:
                _release_dense_warm_start_lock(checkpoint_path)

        cached = _wait_for_linear_projection_warm_start_checkpoint(config, seed, lambda_cc, device)
        if cached is not None:
            return cached

def _train_sparse_etdi_model(
    model: EdgeTriggeredLocalizationSystem,
    dataloaders: dict[str, DataLoader],
    config: ExperimentConfig,
    device: torch.device,
    budget: int,
    lambda_cc: float,
    dense_teacher: EdgeTriggeredLocalizationSystem | None = None,
    chart_representation: str = "head",
    tracker: MetricTracker | None = None,
    output_dir: Path | None = None,
    resume_requested: bool = False,
    strict_budget_enforcement: bool = False,
    activity_target_weight_override: float | None = None,
    budget_band_enforcement: bool = False,
    activity_band_bounds: tuple[float, float] | None = None,
    training_activity_band_lower_margin: float | None = None,
    training_activity_band_upper_margin: float | None = None,
    training_mean_activity_upper_bound: float | None = None,
    checkpoint_selection_requires_unfrozen_encoder: bool = False,
) -> SparseTrainingResult:
    """Train a sparse ETDI model and keep separate localization- and chart-best checkpoints."""

    resume_state = _load_resume_state(output_dir, expected_kind="sparse", resume_requested=resume_requested)
    geometry_aware = lambda_cc > 0.0
    encoder_trainable = config.training.sparse_encoder_unfreeze_epoch <= 1
    if resume_state is not None:
        model.load_state_dict(resume_state["model_state"])
        encoder_trainable = bool(resume_state["encoder_trainable"])
    _set_sparse_encoder_trainable(model, trainable=encoder_trainable)
    _set_sparse_fusion_trainable(model, trainable=True)
    optimizer = _build_sparse_optimizer(model, config)
    scheduler = _build_sparse_scheduler(optimizer, config)
    initial_checkpoint = SparseCheckpoint(
        state_dict=deepcopy(model.state_dict()),
        threshold=0.5,
        epoch=0,
        selection_error=float("inf"),
        selection_gap=float("inf"),
        selection_activity=float("nan"),
        selection_activity_cap_violation=float("inf"),
        selection_activity_floor_violation=float("inf"),
        selection_null_probability=float("nan"),
        selection_null_violation=float("nan"),
        geometry_score=float("inf"),
        avg_trustworthiness=float("nan"),
        avg_continuity=float("nan"),
        kruskal_stress=float("nan"),
        localization_score=float("inf"),
        chart_score=float("inf"),
    )
    best_localization = initial_checkpoint
    best_chart = initial_checkpoint
    patience = 0
    start_epoch = 1
    current_threshold: float | None = None
    last_calibration_epoch = 0
    evals_since_best_localization = 0
    evals_since_best_chart = 0
    best_observed_mean_error = float("inf")
    best_observed_geometry_score = float("inf")
    best_observed_chart_score = float("inf")
    best_observed_avg_tw = float("-inf")
    best_observed_avg_ct = float("-inf")
    best_observed_ks = float("inf")
    previous_eval_snapshot: dict[str, float] | None = None
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state"])
        _move_optimizer_state_to_device(optimizer, device)
        scheduler.load_state_dict(resume_state["scheduler_state"])
        best_localization = _deserialize_sparse_checkpoint(resume_state["best_localization"])
        best_chart = _deserialize_sparse_checkpoint(resume_state["best_chart"])
        patience = int(resume_state["patience"])
        start_epoch = int(resume_state["last_epoch"]) + 1
        current_threshold = resume_state.get("current_threshold")
        last_calibration_epoch = int(resume_state.get("last_calibration_epoch", 0))
        evals_since_best_localization = int(resume_state.get("evals_since_best_localization", 0))
        evals_since_best_chart = int(resume_state.get("evals_since_best_chart", 0))
        best_observed_mean_error = float(
            resume_state.get("best_observed_mean_error", best_localization.selection_error)
        )
        best_observed_geometry_score = float(
            resume_state.get("best_observed_geometry_score", best_chart.geometry_score)
        )
        best_observed_chart_score = float(
            resume_state.get("best_observed_chart_score", best_chart.chart_score)
        )
        best_observed_avg_tw = float(
            resume_state.get("best_observed_avg_trustworthiness", best_chart.avg_trustworthiness)
        )
        best_observed_avg_ct = float(
            resume_state.get("best_observed_avg_continuity", best_chart.avg_continuity)
        )
        best_observed_ks = float(
            resume_state.get("best_observed_kruskal_stress", best_chart.kruskal_stress)
        )
        previous_eval_snapshot = resume_state.get("previous_eval_snapshot")

        if checkpoint_selection_requires_unfrozen_encoder:
            reset_pre_unfreeze_best = False
            if best_localization.epoch < config.training.sparse_encoder_unfreeze_epoch:
                best_localization = initial_checkpoint
                evals_since_best_localization = 0
                reset_pre_unfreeze_best = True
            if best_chart.epoch < config.training.sparse_encoder_unfreeze_epoch:
                best_chart = initial_checkpoint
                evals_since_best_chart = 0
                reset_pre_unfreeze_best = True
            if reset_pre_unfreeze_best:
                patience = 0
    tqdm = get_tqdm()
    selection_split = _selection_split_name(dataloaders)
    use_early_stopping = selection_split == "val"
    if activity_band_bounds is None:
        activity_band_bounds = _activity_band_bounds(config, budget)
    if training_activity_band_lower_margin is None:
        training_activity_band_lower_margin = float(config.training.activity_band_lower_margin)
    if training_activity_band_upper_margin is None:
        training_activity_band_upper_margin = float(config.training.activity_band_upper_margin)
    if training_mean_activity_upper_bound is None:
        training_mean_activity_upper_bound = _sparse_full_budget_mean_activity_upper_bound(
            budget,
            config,
            lambda_cc,
        )
    early_stopping_start_epoch = max(
        config.training.sparse_encoder_unfreeze_epoch,
        config.training.sparse_early_stopping_start_epoch,
    )
    train_loader = dataloaders.get("train_sparse", dataloaders["train"])
    unlabeled_train_loader = dataloaders.get("train_sparse_unlabeled")

    for epoch in tqdm(
        range(start_epoch, config.training.sparse_epochs + 1),
        desc=f"Training sparse model {_budget_display_name(budget)}",
        leave=False,
    ):
        just_unfroze_encoder = False
        if (not encoder_trainable) and epoch >= config.training.sparse_encoder_unfreeze_epoch:
            _set_sparse_encoder_trainable(model, trainable=True)
            encoder_parameters = [
                parameter for parameter in model.encoder.parameters() if parameter.requires_grad
            ]
            if encoder_parameters:
                optimizer.add_param_group(
                    {
                        "name": "encoder",
                        "params": encoder_parameters,
                        "lr": config.training.sparse_encoder_learning_rate,
                    }
                )
                scheduler = _build_sparse_scheduler(optimizer, config)
            encoder_trainable = True
            just_unfroze_encoder = True
        _set_loader_epoch(train_loader, epoch)
        if unlabeled_train_loader is not None:
            _set_loader_epoch(unlabeled_train_loader, epoch)
        underuse_weight = _underuse_weight_for_epoch(config, epoch)
        train_loss, train_stats = _train_epoch_sparse(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            config=config,
            device=device,
            budget=budget,
            epoch=epoch,
            lambda_cc=lambda_cc,
            freeze_encoder=not encoder_trainable,
            underuse_weight=underuse_weight,
            unlabeled_loader=unlabeled_train_loader,
            dense_teacher=dense_teacher,
            activity_band_lower_margin=training_activity_band_lower_margin,
            activity_band_upper_margin=training_activity_band_upper_margin,
            mean_activity_upper_bound=training_mean_activity_upper_bound,
        )
        if epoch % config.tracking.eval_every_epochs == 0:
            threshold_decision = _threshold_decision_for_epoch(
                model=model,
                loader=dataloaders[selection_split],
                device=device,
                target_budget=budget,
                lambda_cc=lambda_cc,
                config=config,
                epoch=epoch,
                chart_representation=chart_representation,
                geometry_aware=geometry_aware,
                current_threshold=current_threshold,
                activity_target_weight_override=activity_target_weight_override,
                budget_band_enforcement=budget_band_enforcement,
                activity_band_bounds=activity_band_bounds,
            )
            selection_payload = threshold_decision.payload
            threshold = float(selection_payload["threshold"])
            current_threshold = threshold
            if threshold_decision.recalibrated:
                last_calibration_epoch = epoch
            selection_scores = _selection_scores_from_metrics(
                selection_payload["metrics"],
                config,
                geometry_aware=geometry_aware,
                target_budget=budget,
                lambda_cc=lambda_cc,
                activity_target_weight_override=activity_target_weight_override,
            )
            selection_error = selection_scores["selection_error"]
            selection_gap = selection_scores["selection_gap"]
            selection_activity = selection_scores["selection_activity"]
            selection_activity_cap_violation = selection_scores["selection_activity_cap_violation"]
            selection_activity_floor_violation = selection_scores["selection_activity_floor_violation"]
            selection_activity_target_deviation = selection_scores["selection_activity_target_deviation"]
            selection_activity_band_violation = _activity_band_violation(
                selection_activity,
                budget,
                config,
                activity_band_bounds=activity_band_bounds,
            )
            selection_null_probability = selection_scores["selection_null_probability"]
            selection_null_violation = selection_scores["selection_null_violation"]
            geometry_score = selection_scores["geometry_score"]
            avg_tw = selection_scores["avg_trustworthiness"]
            avg_ct = selection_scores["avg_continuity"]
            ks = selection_scores["kruskal_stress"]
            localization_score = selection_scores["localization_score"]
            chart_score = selection_scores["chart_score"]
            scheduler_score = selection_scores["scheduler_score"]
            checkpoint = SparseCheckpoint(
                state_dict=deepcopy(model.state_dict()),
                threshold=float(threshold),
                epoch=epoch,
                selection_error=float(selection_error),
                selection_gap=float(selection_gap),
                selection_activity=float(selection_activity),
                selection_activity_cap_violation=float(selection_activity_cap_violation),
                selection_activity_floor_violation=float(selection_activity_floor_violation),
                selection_null_probability=float(selection_null_probability),
                selection_null_violation=float(selection_null_violation),
                geometry_score=float(geometry_score),
                avg_trustworthiness=float(avg_tw),
                avg_continuity=float(avg_ct),
                kruskal_stress=float(ks),
                localization_score=float(localization_score),
                chart_score=float(chart_score),
            )
            checkpoint_selection_eligible = _sparse_checkpoint_selection_eligible(
                checkpoint_selection_requires_unfrozen_encoder=checkpoint_selection_requires_unfrozen_encoder,
                encoder_trainable=encoder_trainable,
            )
            localization_candidate_key = _sparse_checkpoint_selection_key(
                checkpoint,
                config=config,
                target_budget=budget,
                lambda_cc=lambda_cc,
                objective="localization",
                strict_budget_enforcement=strict_budget_enforcement,
                budget_band_enforcement=budget_band_enforcement,
                activity_band_bounds=activity_band_bounds,
            )
            best_localization_key = _sparse_checkpoint_selection_key(
                best_localization,
                config=config,
                target_budget=budget,
                lambda_cc=lambda_cc,
                objective="localization",
                strict_budget_enforcement=strict_budget_enforcement,
                budget_band_enforcement=budget_band_enforcement,
                activity_band_bounds=activity_band_bounds,
            )
            chart_candidate_key = _sparse_checkpoint_selection_key(
                checkpoint,
                config=config,
                target_budget=budget,
                lambda_cc=lambda_cc,
                objective="chart",
                strict_budget_enforcement=strict_budget_enforcement,
                budget_band_enforcement=budget_band_enforcement,
                activity_band_bounds=activity_band_bounds,
            )
            best_chart_key = _sparse_checkpoint_selection_key(
                best_chart,
                config=config,
                target_budget=budget,
                lambda_cc=lambda_cc,
                objective="chart",
                strict_budget_enforcement=strict_budget_enforcement,
                budget_band_enforcement=budget_band_enforcement,
                activity_band_bounds=activity_band_bounds,
            )
            localization_improved = checkpoint_selection_eligible and (
                localization_candidate_key < best_localization_key
            )
            chart_improved = checkpoint_selection_eligible and (chart_candidate_key < best_chart_key)
            if checkpoint_selection_eligible:
                next_evals_since_best_localization = 0 if localization_improved else (
                    evals_since_best_localization + 1
                )
                next_evals_since_best_chart = 0 if chart_improved else (evals_since_best_chart + 1)
            else:
                next_evals_since_best_localization = evals_since_best_localization
                next_evals_since_best_chart = evals_since_best_chart
            best_observed_mean_error = min(best_observed_mean_error, float(selection_error))
            best_observed_geometry_score = min(best_observed_geometry_score, float(geometry_score))
            best_observed_chart_score = min(best_observed_chart_score, float(chart_score))
            if np.isfinite(avg_tw):
                best_observed_avg_tw = max(best_observed_avg_tw, float(avg_tw))
            if np.isfinite(avg_ct):
                best_observed_avg_ct = max(best_observed_avg_ct, float(avg_ct))
            if np.isfinite(ks):
                best_observed_ks = min(best_observed_ks, float(ks))
            previous_mean_error = None if previous_eval_snapshot is None else previous_eval_snapshot.get("mean_error")
            previous_geometry_score = (
                None if previous_eval_snapshot is None else previous_eval_snapshot.get("geometry_score")
            )
            previous_avg_tw = None if previous_eval_snapshot is None else previous_eval_snapshot.get("avg_trustworthiness")
            previous_avg_ct = None if previous_eval_snapshot is None else previous_eval_snapshot.get("avg_continuity")
            previous_ks = None if previous_eval_snapshot is None else previous_eval_snapshot.get("kruskal_stress")
            if tracker is not None:
                metric_prefix = "val" if use_early_stopping else "selection"
                row = {"epoch": epoch, "train_loss": train_loss, **train_stats}
                row.update(_optimizer_learning_rates(optimizer))
                row.update(
                    {
                        "threshold": float(threshold),
                        "threshold_calibration_mode": _threshold_calibration_mode(config),
                        "threshold_recalibrated": float(threshold_decision.recalibrated),
                        "threshold_recalibration_reason": threshold_decision.reason,
                        "threshold_epochs_since_recalibration": float(
                            threshold_decision.epochs_since_recalibration
                        ),
                        "threshold_candidates_evaluated": float(threshold_decision.searched_candidates),
                        "train_underuse_weight": underuse_weight,
                        "checkpoint_selection_requires_unfrozen_encoder": float(
                            checkpoint_selection_requires_unfrozen_encoder
                        ),
                        "checkpoint_selection_eligible": float(checkpoint_selection_eligible),
                        "encoder_trainable": float(encoder_trainable),
                        f"{metric_prefix}_mean_error": selection_error,
                        f"{metric_prefix}_budget_gap": selection_gap,
                        f"{metric_prefix}_mean_activity": selection_activity,
                        f"{metric_prefix}_activity_cap_violation": selection_activity_cap_violation,
                        f"{metric_prefix}_activity_floor_violation": selection_activity_floor_violation,
                        f"{metric_prefix}_activity_band_violation": selection_activity_band_violation,
                        f"{metric_prefix}_activity_target_deviation": selection_activity_target_deviation,
                        f"{metric_prefix}_null_report_probability": selection_null_probability,
                        f"{metric_prefix}_null_report_violation": selection_null_violation,
                        f"{metric_prefix}_geometry_score": geometry_score,
                        f"{metric_prefix}_avg_trustworthiness": avg_tw,
                        f"{metric_prefix}_avg_continuity": avg_ct,
                        f"{metric_prefix}_kruskal_stress": ks,
                        f"{metric_prefix}_localization_score": localization_score,
                        f"{metric_prefix}_chart_score": chart_score,
                        f"{metric_prefix}_scheduler_score": scheduler_score,
                        f"{metric_prefix}_best_mean_error_so_far": best_observed_mean_error,
                        f"{metric_prefix}_best_geometry_score_so_far": best_observed_geometry_score,
                        f"{metric_prefix}_best_chart_score_so_far": best_observed_chart_score,
                        f"{metric_prefix}_best_avg_trustworthiness_so_far": best_observed_avg_tw,
                        f"{metric_prefix}_best_avg_continuity_so_far": best_observed_avg_ct,
                        f"{metric_prefix}_best_kruskal_stress_so_far": best_observed_ks,
                        f"{metric_prefix}_mean_error_from_best": float(selection_error - best_observed_mean_error),
                        f"{metric_prefix}_geometry_score_from_best": float(geometry_score - best_observed_geometry_score),
                        f"{metric_prefix}_chart_score_from_best": float(chart_score - best_observed_chart_score),
                        f"{metric_prefix}_avg_trustworthiness_from_best": float(best_observed_avg_tw - avg_tw),
                        f"{metric_prefix}_avg_continuity_from_best": float(best_observed_avg_ct - avg_ct),
                        f"{metric_prefix}_kruskal_stress_from_best": float(ks - best_observed_ks),
                        f"{metric_prefix}_mean_error_delta": _selection_delta(selection_error, previous_mean_error),
                        f"{metric_prefix}_geometry_score_delta": _selection_delta(
                            geometry_score, previous_geometry_score
                        ),
                        f"{metric_prefix}_avg_trustworthiness_delta": _selection_delta(avg_tw, previous_avg_tw),
                        f"{metric_prefix}_avg_continuity_delta": _selection_delta(avg_ct, previous_avg_ct),
                        f"{metric_prefix}_kruskal_stress_delta": _selection_delta(ks, previous_ks),
                        f"{metric_prefix}_evals_since_best_localization": float(
                            next_evals_since_best_localization
                        ),
                        f"{metric_prefix}_evals_since_best_chart": float(next_evals_since_best_chart),
                    }
                )
                if config.tracking.evaluate_test_split:
                    test_payload = _evaluate_etdi_model(
                        model=model,
                        loader=dataloaders["test"],
                        device=device,
                        target_budget=budget,
                        threshold=float(threshold),
                        config=config,
                        collect_bundle=False,
                        chart_representation=chart_representation,
                    )
                    test_scores = _selection_scores_from_metrics(
                        test_payload["metrics"],
                        config,
                        geometry_aware=geometry_aware,
                        target_budget=budget,
                        lambda_cc=lambda_cc,
                        activity_target_weight_override=activity_target_weight_override,
                    )
                    row["test_mean_error"] = test_scores["selection_error"]
                    row["test_budget_gap"] = test_scores["selection_gap"]
                    row["test_mean_activity"] = test_scores["selection_activity"]
                    row["test_activity_cap_violation"] = test_scores["selection_activity_cap_violation"]
                    row["test_activity_floor_violation"] = test_scores["selection_activity_floor_violation"]
                    row["test_activity_target_deviation"] = test_scores["selection_activity_target_deviation"]
                    row["test_null_report_probability"] = test_scores["selection_null_probability"]
                    row["test_geometry_score"] = test_scores["geometry_score"]
                    row["test_avg_trustworthiness"] = test_scores["avg_trustworthiness"]
                    row["test_avg_continuity"] = test_scores["avg_continuity"]
                    row["test_kruskal_stress"] = test_scores["kruskal_stress"]
                    row["test_localization_score"] = test_scores["localization_score"]
                    row["test_chart_score"] = test_scores["chart_score"]
                    row["test_scheduler_score"] = test_scores["scheduler_score"]
                tracker.log(row)
            scheduler.step(scheduler_score)
            improved = False
            if localization_improved:
                best_localization = checkpoint
                improved = True
            evals_since_best_localization = next_evals_since_best_localization
            if chart_improved:
                best_chart = checkpoint
                improved = True
            evals_since_best_chart = next_evals_since_best_chart
            previous_eval_snapshot = {
                "mean_error": float(selection_error),
                "geometry_score": float(geometry_score),
                "avg_trustworthiness": float(avg_tw),
                "avg_continuity": float(avg_ct),
                "kruskal_stress": float(ks),
            }
            if improved:
                patience = 0
            elif use_early_stopping and epoch >= early_stopping_start_epoch:
                patience += 1
                if patience >= config.training.sparse_early_stopping_patience:
                    break
        if output_dir is not None:
            _atomic_torch_save(
                {
                    "kind": "sparse",
                    "last_epoch": epoch,
                    "model_state": _to_cpu_payload(model.state_dict()),
                    "optimizer_state": _to_cpu_payload(optimizer.state_dict()),
                    "scheduler_state": _to_cpu_payload(scheduler.state_dict()),
                    "encoder_trainable": bool(encoder_trainable),
                    "current_threshold": None if current_threshold is None else float(current_threshold),
                    "last_calibration_epoch": int(last_calibration_epoch),
                    "evals_since_best_localization": int(evals_since_best_localization),
                    "evals_since_best_chart": int(evals_since_best_chart),
                    "best_observed_mean_error": float(best_observed_mean_error),
                    "best_observed_geometry_score": float(best_observed_geometry_score),
                    "best_observed_chart_score": float(best_observed_chart_score),
                    "best_observed_avg_trustworthiness": float(best_observed_avg_tw),
                    "best_observed_avg_continuity": float(best_observed_avg_ct),
                    "best_observed_kruskal_stress": float(best_observed_ks),
                    "previous_eval_snapshot": previous_eval_snapshot,
                    "best_localization": _serialize_sparse_checkpoint(best_localization),
                    "best_chart": _serialize_sparse_checkpoint(best_chart),
                    "patience": int(patience),
                },
                _training_state_path(output_dir),
            )

    _set_sparse_encoder_trainable(model, trainable=True)
    _set_sparse_fusion_trainable(model, trainable=True)
    return SparseTrainingResult(localization=best_localization, chart=best_chart)

def _fit_pca_from_loader(loader: DataLoader, max_samples: int, seed: int) -> np.ndarray:
    """Collect up to `max_samples` flattened CSI observations for PCA fitting."""

    flattened = []
    rng = np.random.default_rng(seed)
    collected = 0
    for batch in loader:
        features = batch["features"].numpy()
        batch_size, seq_len, num_arrays, grid_rows, grid_cols, carriers, components = features.shape
        reshaped = features.reshape(
            batch_size * seq_len * num_arrays,
            grid_rows * grid_cols * carriers * components,
        )
        if collected >= max_samples:
            break
        if reshaped.shape[0] + collected <= max_samples:
            flattened.append(reshaped)
            collected += reshaped.shape[0]
            continue
        remaining = max_samples - collected
        indices = rng.choice(reshaped.shape[0], size=remaining, replace=False)
        flattened.append(reshaped[indices])
        collected += remaining
        break
    return np.concatenate(flattened, axis=0)

############################# METRICS AND CHECKPOINTS HELPERS ###########################

def _method_output_dir(config: ExperimentConfig, method: str, seed: int, budget: int | None) -> Path:
    """Return the output directory for one method/seed/budget combination."""

    runs_dir = config.artifacts.runs_dir if config.artifacts is not None else Path("outputs/runs")
    suffix = f"budget={budget}" if budget is not None else "budget=dense"
    return ensure_dir(runs_dir / method / f"seed={seed}" / suffix)

def _budget_display_name(budget: int | None) -> str:
    """Return the user-facing label for one budget rung."""

    return "dense" if budget is None else f"K<={int(budget)}"

def _save_summary(
    output_dir: Path,
    method: str,
    seed: int,
    budget: int | None,
    threshold: float | None,
    model: nn.Module,
    extra: dict[str, Any],
    file_name: str = "summary.json",
) -> None:
    """Write a compact run summary for downstream artifact aggregation."""

    summary = {
        "method": method,
        "seed": seed,
        "budget": budget,
        "budget_display_name": _budget_display_name(budget),
        "threshold": threshold,
        "parameter_count": parameter_count(model),
        **extra,
    }
    save_json(output_dir / file_name, summary)
    runtime_keys = {
        key: value
        for key, value in extra.items()
        if key.startswith("runtime_") or key.endswith("_runtime_seconds")
    }
    if runtime_keys:
        _update_tracking_metadata(output_dir, runtime_keys)

def _save_sparse_checkpoint_outputs(
    output_dir: Path,
    method: str,
    seed: int,
    budget: int,
    model: EdgeTriggeredLocalizationSystem,
    checkpoint: SparseCheckpoint,
    checkpoint_role: str,
    checkpoint_file_name: str,
    summary_file_name: str,
    bundle_tag: str | None,
    dataloaders: dict[str, DataLoader],
    config: ExperimentConfig,
    device: torch.device,
    selection_split: str,
    lambda_cc: float,
    chart_representation: str,
    runtime_metadata: dict[str, Any] | None = None,
) -> None:
    """Evaluate and persist one selected sparse ETDI checkpoint."""

    model.load_state_dict(checkpoint.state_dict)
    _save_model_checkpoint(model, output_dir / checkpoint_file_name)
    selection_payload = _evaluate_etdi_model(
        model,
        dataloaders[selection_split],
        device,
        budget,
        checkpoint.threshold,
        config,
        chart_representation=chart_representation,
    )
    _save_bundle(output_dir, selection_split, selection_payload, tag=bundle_tag)
    del selection_payload

    test_payload = _evaluate_etdi_model(
        model,
        dataloaders["test"],
        device,
        budget,
        checkpoint.threshold,
        config,
        chart_representation=chart_representation,
    )
    _save_bundle(output_dir, "test", test_payload, tag=bundle_tag)
    del test_payload

    metric_prefix = "val" if selection_split == "val" else "selection"
    _save_summary(
        output_dir,
        method,
        seed,
        budget,
        checkpoint.threshold,
        model,
        {
            "lambda_cc": lambda_cc,
            "selection_split": selection_split,
            "chart_representation": chart_representation,
            "method_display_name": _method_display_name(method, config),
            "threshold_calibration_name": _threshold_calibration_name(method, config),
            "threshold_calibration_mode": _threshold_calibration_mode(config),
            "threshold_calibration_interval": 1,
            "checkpoint_role": checkpoint_role,
            "best_epoch": checkpoint.epoch,
            f"{metric_prefix}_mean_error": checkpoint.selection_error,
            f"{metric_prefix}_budget_gap": checkpoint.selection_gap,
            f"{metric_prefix}_mean_activity": checkpoint.selection_activity,
            f"{metric_prefix}_activity_cap_violation": checkpoint.selection_activity_cap_violation,
            f"{metric_prefix}_activity_floor_violation": checkpoint.selection_activity_floor_violation,
            f"{metric_prefix}_activity_band_violation": _activity_band_violation(
                checkpoint.selection_activity,
                budget,
                config,
                activity_band_bounds=_method_activity_band_bounds(method, config, budget),
            ),
            f"{metric_prefix}_activity_target_deviation": abs(checkpoint.selection_activity - float(budget)),
            f"{metric_prefix}_null_report_probability": checkpoint.selection_null_probability,
            f"{metric_prefix}_null_report_violation": checkpoint.selection_null_violation,
            f"{metric_prefix}_geometry_score": checkpoint.geometry_score,
            f"{metric_prefix}_avg_trustworthiness": checkpoint.avg_trustworthiness,
            f"{metric_prefix}_avg_continuity": checkpoint.avg_continuity,
            f"{metric_prefix}_kruskal_stress": checkpoint.kruskal_stress,
            f"{metric_prefix}_localization_score": checkpoint.localization_score,
            f"{metric_prefix}_chart_score": checkpoint.chart_score,
            **({} if runtime_metadata is None else runtime_metadata),
        },
        file_name=summary_file_name,
    )

def run_experiments(
    config: ExperimentConfig,
    methods_override: list[str] | None = None,
    budgets_override: list[int] | None = None,
    run_specs_override: list[str] | None = None,
    resume_from: str | None = None,
) -> None:
    """Run the configured experiment suite across all requested seeds, methods, and budgets."""

    if config.artifacts is None:
        raise RuntimeError("Artifact paths must be set in the experiment config.")

    device = torch.device(config.training.device)
    ensure_dir(config.artifacts.runs_dir)

    if run_specs_override is not None and (methods_override is not None or budgets_override is not None):
        raise ValueError("run_specs_override cannot be combined with methods_override or budgets_override.")

    valid_methods = set(config.methods) | set(KNOWN_METHODS)
    valid_budgets = set(config.training.budgets)
    if budgets_override is not None:
        unknown_budgets = [budget for budget in budgets_override if budget not in valid_budgets]
        if unknown_budgets:
            raise ValueError(f"Unknown budgets requested: {unknown_budgets}")

    active_specs: list[tuple[str, int | None]]
    if run_specs_override is not None:
        active_specs = [_parse_run_spec(spec) for spec in run_specs_override]
    else:
        active_methods = methods_override if methods_override is not None else config.methods
        active_specs = [(method, None) for method in active_methods]

    for method, budget_override in active_specs:
        if method not in valid_methods:
            raise ValueError(f"Unknown method requested: {method}")
        if budget_override is not None:
            if budget_override not in valid_budgets:
                raise ValueError(f"Unknown budget requested for {method}: {budget_override}")
            if method not in BUDGETED_METHODS and method != "dense_reference":
                raise ValueError(f"Method {method} does not support budgeted run specs.")

    resume_requested = resume_from is not None

    for seed in config.seeds:
        set_random_seed(seed)
        dataloaders = _build_dataloaders(config, seed)
        selection_split = _selection_split_name(dataloaders)
        tqdm = get_tqdm()
        dense_warm_starts: dict[float, EdgeTriggeredLocalizationSystem] = {}
        linear_projection_warm_starts: dict[float, LinearProjectionLocalizationSystem] = {}

        for method, budget_override in tqdm(active_specs, desc=f"Methods (seed={seed})", leave=True):
            active_budgets = (
                [budget_override]
                if budget_override is not None
                else (budgets_override if budgets_override is not None else config.training.budgets)
            )
            if method == "dense_reference":
                run_started_at_utc = _utc_now_iso()
                run_start_time = time.time()
                if budget_override is not None and budget_override != NUM_ARRAYS:
                    raise ValueError(f"dense_reference only supports budget {NUM_ARRAYS}, got {budget_override}.")
                train_dir = _method_output_dir(config, method, seed, NUM_ARRAYS)
                tracker = MetricTracker(
                    output_dir=train_dir,
                    tracking_config=config.tracking,
                    run_name=f"{method}-seed{seed}-budget{NUM_ARRAYS}",
                    metadata={"method": method, "seed": seed, "budget": NUM_ARRAYS},
                    resume=resume_requested,
                )
                model = EdgeTriggeredLocalizationSystem(config.model, num_arrays=NUM_ARRAYS, trigger_name=None).to(device)
                model = _train_dense_reference_model(
                    model,
                    dataloaders,
                    config,
                    device,
                    lambda_cc=config.training.lambda_cc,
                    tracker=tracker,
                    eval_target_budget=NUM_ARRAYS,
                    eval_gate_mode="dense",
                    output_dir=train_dir,
                    resume_requested=resume_requested,
                )
                tracker.close()
                _maybe_save_dense_warm_start_checkpoint(config, seed, config.training.lambda_cc, model)
                dense_warm_starts[config.training.lambda_cc] = deepcopy(model).cpu()
                _save_dense_helper_outputs(
                    output_dir=train_dir,
                    method=method,
                    seed=seed,
                    lambda_cc=config.training.lambda_cc,
                    model=model,
                    dataloaders=dataloaders,
                    config=config,
                    device=device,
                    selection_split=selection_split,
                    source_history_dir=train_dir,
                    runtime_metadata=_runtime_metadata(
                        run_started_at_utc,
                        time.time() - run_start_time,
                    ),
                )
                def _export_dense_reference_outputs() -> None:
                    selection_payload = _evaluate_dense_model(
                        model,
                        dataloaders[selection_split],
                        device,
                        NUM_ARRAYS,
                        config,
                        gate_mode="dense",
                        seed=seed,
                    )
                    test_payload = _evaluate_dense_model(
                        model,
                        dataloaders["test"],
                        device,
                        NUM_ARRAYS,
                        config,
                        gate_mode="dense",
                        seed=seed,
                    )
                    output_dir = train_dir
                    _save_bundle(output_dir, selection_split, selection_payload)
                    _save_bundle(output_dir, "test", test_payload)
                    _save_summary(
                        output_dir,
                        method,
                        seed,
                        NUM_ARRAYS,
                        None,
                        model,
                        {
                            "selection_split": selection_split,
                            **_runtime_metadata(run_started_at_utc, time.time() - run_start_time),
                        },
                    )

                _run_with_artifact_export_lock(config, seed=seed, method=method, action=_export_dense_reference_outputs)
                continue

            if method in BUDGETED_BASELINE_METHODS - {"linear_projection_drift"}:
                method_started_at_utc = _utc_now_iso()
                method_start_time = time.time()
                lambda_cc = NON_CHARTING_BASELINE_LAMBDA_CC
                base_method = _base_baseline_method_name(method)
                cache_family = _dense_warm_start_cache_family_for_method(method)
                train_dir = _method_output_dir(config, method, seed, None)
                dense_model = dense_warm_starts.get(lambda_cc)
                if dense_model is None:
                    dense_model = _get_or_train_dense_warm_start(
                        config=config,
                        dataloaders=dataloaders,
                        device=device,
                        seed=seed,
                        lambda_cc=lambda_cc,
                        resume_requested=resume_requested,
                        cache_family=cache_family,
                        cache_role=f"{method}_dense_warm_start_cache",
                        run_name_prefix=f"{method}-dense-warm-start",
                    )
                    dense_warm_starts[lambda_cc] = deepcopy(dense_model).cpu()
                model = dense_model
                if next(model.parameters()).device != device:
                    model = deepcopy(model).to(device)
                _save_dense_helper_outputs(
                    output_dir=train_dir,
                    method=method,
                    seed=seed,
                    lambda_cc=lambda_cc,
                    model=model,
                    dataloaders=dataloaders,
                    config=config,
                    device=device,
                    selection_split=selection_split,
                    source_history_dir=_dense_warm_start_cache_dir(
                        config,
                        seed,
                        lambda_cc,
                        cache_family=cache_family,
                    ),
                    runtime_metadata=_runtime_metadata(
                        method_started_at_utc,
                        time.time() - method_start_time,
                    ),
                )
                shared_backbone_runtime_seconds = float(time.time() - method_start_time)
                validation_cached_batches = _cache_dense_latent_batches(
                    model,
                    dataloaders[selection_split],
                    device,
                    include_received_power_scores=(base_method == "received_power"),
                )

                for budget in tqdm(active_budgets, desc=f"{method} budgets", leave=False):
                    budget_started_at_utc = _utc_now_iso()
                    budget_start_time = time.time()
                    budget_output_dir = _method_output_dir(config, method, seed, budget)
                    search_logger = _threshold_search_logger(
                        budget_output_dir,
                        method=method,
                        seed=seed,
                        budget=budget,
                        selection_split=selection_split,
                    )
                    activity_target_weight_override = (
                        _strict_budget_activity_target_weight(
                            config,
                            target_budget=budget,
                            lambda_cc=lambda_cc,
                        )
                        if method in STRICT_BUDGET_BASELINE_METHODS
                        else None
                    )
                    if base_method == "uniform_random":
                        selection_payload = _select_uniform_random_validation_payload(
                            model,
                            validation_cached_batches,
                            device=device,
                            target_budget=budget,
                            lambda_cc=lambda_cc,
                            config=config,
                            seed=seed,
                            activity_target_weight_override=activity_target_weight_override,
                            search_logger=search_logger,
                        )
                    elif base_method == "received_power":
                        selection_payload = _select_static_threshold_validation_payload(
                            model,
                            validation_cached_batches,
                            device=device,
                            target_budget=budget,
                            lambda_cc=lambda_cc,
                            config=config,
                            activity_target_weight_override=activity_target_weight_override,
                            seed=seed,
                            search_logger=search_logger,
                        )
                    else:
                        selection_payload = _select_dynamic_threshold_validation_payload(
                            model,
                            validation_cached_batches,
                            device=device,
                            target_budget=budget,
                            lambda_cc=lambda_cc,
                            config=config,
                            activity_target_weight_override=activity_target_weight_override,
                            seed=seed,
                            search_logger=search_logger,
                        )
                    threshold = selection_payload["threshold"]
                    random_probability = selection_payload["random_probability"]

                    gate_mode = {
                        "uniform_random": "uniform_random",
                        "received_power": "received_power",
                        "latent_drift": "latent_drift",
                    }[base_method]
                    def _export_baseline_budget_outputs() -> None:
                        selection_payload = _evaluate_dense_model(
                            model=model,
                            loader=dataloaders[selection_split],
                            device=device,
                            target_budget=budget,
                            config=config,
                            gate_mode=gate_mode,
                            threshold=threshold,
                            random_probability=random_probability,
                            seed=seed,
                        )
                        test_payload = _evaluate_dense_model(
                            model=model,
                            loader=dataloaders["test"],
                            device=device,
                            target_budget=budget,
                            config=config,
                            gate_mode=gate_mode,
                            threshold=threshold,
                            random_probability=random_probability,
                            seed=seed,
                        )
                        output_dir = budget_output_dir
                        _save_bundle(output_dir, selection_split, selection_payload)
                        _save_bundle(output_dir, "test", test_payload)
                        budget_runtime_seconds = float(time.time() - budget_start_time)
                        _save_summary(
                            output_dir,
                            method,
                            seed,
                            budget,
                            threshold,
                            model,
                            {
                                "lambda_cc": lambda_cc,
                                "selection_split": selection_split,
                                **(
                                    {"random_probability": float(random_probability)}
                                    if random_probability is not None
                                    else {}
                                ),
                                **_runtime_metadata(
                                    method_started_at_utc,
                                    shared_backbone_runtime_seconds + budget_runtime_seconds,
                                    shared_backbone_runtime_seconds=shared_backbone_runtime_seconds,
                                    budget_runtime_seconds=budget_runtime_seconds,
                                    budget_runtime_started_at_utc=budget_started_at_utc,
                                ),
                            },
                        )

                    _run_with_artifact_export_lock(
                        config,
                        seed=seed,
                        method=method,
                        action=_export_baseline_budget_outputs,
                    )
                continue

            if method == "linear_projection_drift":
                method_started_at_utc = _utc_now_iso()
                method_start_time = time.time()
                lambda_cc = NON_CHARTING_BASELINE_LAMBDA_CC
                train_dir = _method_output_dir(config, method, seed, None)
                model = linear_projection_warm_starts.get(lambda_cc)
                if model is None:
                    model = _get_or_train_linear_projection_warm_start(
                        config=config,
                        dataloaders=dataloaders,
                        device=device,
                        seed=seed,
                        lambda_cc=lambda_cc,
                        resume_requested=resume_requested,
                    )
                    linear_projection_warm_starts[lambda_cc] = deepcopy(model).cpu()
                if next(model.parameters()).device != device:
                    model = deepcopy(model).to(device)
                _save_dense_helper_outputs(
                    output_dir=train_dir,
                    method=method,
                    seed=seed,
                    lambda_cc=lambda_cc,
                    model=model,
                    dataloaders=dataloaders,
                    config=config,
                    device=device,
                    selection_split=selection_split,
                    source_history_dir=_linear_projection_warm_start_cache_dir(config, seed, lambda_cc),
                    runtime_metadata=_runtime_metadata(
                        method_started_at_utc,
                        time.time() - method_start_time,
                    ),
                )
                shared_backbone_runtime_seconds = float(time.time() - method_start_time)
                validation_cached_batches = _cache_dense_latent_batches(
                    model,
                    dataloaders[selection_split],
                    device,
                )

                for budget in tqdm(active_budgets, desc=f"{method} budgets", leave=False):
                    budget_started_at_utc = _utc_now_iso()
                    budget_start_time = time.time()
                    budget_output_dir = _method_output_dir(config, method, seed, budget)
                    search_logger = _threshold_search_logger(
                        budget_output_dir,
                        method=method,
                        seed=seed,
                        budget=budget,
                        selection_split=selection_split,
                    )
                    activity_target_weight_override = (
                        _strict_budget_activity_target_weight(
                            config,
                            target_budget=budget,
                            lambda_cc=lambda_cc,
                        )
                        if method in STRICT_BUDGET_BASELINE_METHODS
                        else None
                    )
                    selection_payload = _select_dynamic_threshold_validation_payload(
                        model,
                        validation_cached_batches,
                        device=device,
                        target_budget=budget,
                        lambda_cc=lambda_cc,
                        config=config,
                        activity_target_weight_override=activity_target_weight_override,
                        seed=seed,
                        search_logger=search_logger,
                    )
                    threshold = selection_payload["threshold"]
                    def _export_linear_projection_budget_outputs() -> None:
                        selection_payload = _evaluate_dense_model(
                            model=model,
                            loader=dataloaders[selection_split],
                            device=device,
                            target_budget=budget,
                            config=config,
                            gate_mode="latent_drift",
                            threshold=threshold,
                            seed=seed,
                        )
                        test_payload = _evaluate_dense_model(
                            model=model,
                            loader=dataloaders["test"],
                            device=device,
                            target_budget=budget,
                            config=config,
                            gate_mode="latent_drift",
                            threshold=threshold,
                            seed=seed,
                        )
                        output_dir = budget_output_dir
                        _save_bundle(output_dir, selection_split, selection_payload)
                        _save_bundle(output_dir, "test", test_payload)
                        budget_runtime_seconds = float(time.time() - budget_start_time)
                        _save_summary(
                            output_dir,
                            method,
                            seed,
                            budget,
                            threshold,
                            model,
                            {
                                "lambda_cc": lambda_cc,
                                "selection_split": selection_split,
                                **_runtime_metadata(
                                    method_started_at_utc,
                                    shared_backbone_runtime_seconds + budget_runtime_seconds,
                                    shared_backbone_runtime_seconds=shared_backbone_runtime_seconds,
                                    budget_runtime_seconds=budget_runtime_seconds,
                                    budget_runtime_started_at_utc=budget_started_at_utc,
                                ),
                            },
                        )

                    _run_with_artifact_export_lock(
                        config,
                        seed=seed,
                        method=method,
                        action=_export_linear_projection_budget_outputs,
                    )
                continue

            sparse_settings = _sparse_method_settings(method, config)
            trigger_name = sparse_settings.trigger_name
            lambda_cc = sparse_settings.lambda_cc
            chart_representation = sparse_settings.chart_representation

            for budget in tqdm(active_budgets, desc=f"{method} budgets", leave=False):
                budget_started_at_utc = _utc_now_iso()
                budget_start_time = time.time()
                train_dir = _method_output_dir(config, method, seed, budget)
                method_display_name = _method_display_name(method, config)
                strict_budget_enforcement = _strict_sparse_budget_enforcement(method, budget)
                budget_band_enforcement = _budget_band_sparse_enforcement(method, budget)
                activity_target_weight_override = _sparse_activity_target_weight_override(
                    method,
                    config,
                    target_budget=budget,
                    lambda_cc=lambda_cc,
                )
                activity_band_bounds = _method_activity_band_bounds(
                    method,
                    config,
                    budget,
                )
                (
                    training_activity_band_lower_margin,
                    training_activity_band_upper_margin,
                    training_mean_activity_upper_bound,
                ) = _method_training_activity_band_settings(
                    method,
                    config,
                    target_budget=budget,
                    lambda_cc=lambda_cc,
                )
                tracker = MetricTracker(
                    output_dir=train_dir,
                    tracking_config=config.tracking,
                    run_name=f"{method_display_name}-seed{seed}-budget{budget}",
                    metadata={
                        "method": method,
                        "method_display_name": method_display_name,
                        "seed": seed,
                        "budget": budget,
                        "lambda_cc": lambda_cc,
                        "threshold_calibration_name": _threshold_calibration_name(method, config),
                        "threshold_calibration_mode": _threshold_calibration_mode(config),
                        "threshold_calibration_interval": 1,
                    },
                    resume=resume_requested,
                )
                model = EdgeTriggeredLocalizationSystem(config.model, num_arrays=NUM_ARRAYS, trigger_name=trigger_name).to(device)
                dense_model = dense_warm_starts.get(lambda_cc)
                teacher_model: EdgeTriggeredLocalizationSystem | None = None
                if dense_model is None:
                    dense_model = _get_or_train_dense_warm_start(
                        config=config,
                        dataloaders=dataloaders,
                        device=device,
                        seed=seed,
                        lambda_cc=lambda_cc,
                        resume_requested=resume_requested,
                    )
                    dense_warm_starts[lambda_cc] = deepcopy(dense_model).cpu()
                helper_dir = _method_output_dir(config, method, seed, None)
                helper_model = dense_model
                if next(helper_model.parameters()).device != device:
                    helper_model = deepcopy(helper_model).to(device)
                _freeze_module(helper_model)
                helper_model.eval()
                _save_dense_helper_outputs(
                    output_dir=helper_dir,
                    method=method,
                    seed=seed,
                    lambda_cc=lambda_cc,
                    model=helper_model,
                    dataloaders=dataloaders,
                    config=config,
                    device=device,
                    selection_split=selection_split,
                    source_history_dir=_dense_warm_start_cache_dir(config, seed, lambda_cc),
                )
                if config.training.sparse_warm_start_from_dense:
                    _initialize_sparse_from_dense(model, dense_model, target_budget=budget)
                teacher_model = helper_model
                sparse_result = _train_sparse_etdi_model(
                    model=model,
                    dataloaders=dataloaders,
                    config=config,
                    device=device,
                    budget=budget,
                    lambda_cc=lambda_cc,
                    dense_teacher=teacher_model,
                    chart_representation=chart_representation,
                    tracker=tracker,
                    output_dir=train_dir,
                    resume_requested=resume_requested,
                    strict_budget_enforcement=strict_budget_enforcement,
                    activity_target_weight_override=activity_target_weight_override,
                    budget_band_enforcement=budget_band_enforcement,
                    activity_band_bounds=activity_band_bounds,
                    training_activity_band_lower_margin=training_activity_band_lower_margin,
                    training_activity_band_upper_margin=training_activity_band_upper_margin,
                    training_mean_activity_upper_bound=training_mean_activity_upper_bound,
                    checkpoint_selection_requires_unfrozen_encoder=_post_unfreeze_sparse_checkpoint_selection(
                        method
                    ),
                )
                tracker.close()
                output_dir = train_dir
                runtime_metadata = _runtime_metadata(
                    budget_started_at_utc,
                    time.time() - budget_start_time,
                )
                def _export_sparse_budget_outputs() -> None:
                    _save_sparse_checkpoint_outputs(
                        output_dir=output_dir,
                        method=method,
                        seed=seed,
                        budget=budget,
                        model=model,
                        checkpoint=sparse_result.localization,
                        checkpoint_role="localization_best",
                        checkpoint_file_name="model_best_localization.pt",
                        summary_file_name="summary.json",
                        bundle_tag=None,
                        dataloaders=dataloaders,
                        config=config,
                        device=device,
                        selection_split=selection_split,
                        lambda_cc=lambda_cc,
                        chart_representation=chart_representation,
                        runtime_metadata=runtime_metadata,
                    )
                    _save_sparse_checkpoint_outputs(
                        output_dir=output_dir,
                        method=method,
                        seed=seed,
                        budget=budget,
                        model=model,
                        checkpoint=sparse_result.chart,
                        checkpoint_role="chart_best",
                        checkpoint_file_name="model_best_chart.pt",
                        summary_file_name="summary_chart_best.json",
                        bundle_tag="chart_best",
                        dataloaders=dataloaders,
                        config=config,
                        device=device,
                        selection_split=selection_split,
                        lambda_cc=lambda_cc,
                        chart_representation=chart_representation,
                        runtime_metadata=runtime_metadata,
                    )

                _run_with_artifact_export_lock(
                    config,
                    seed=seed,
                    method=method,
                    action=_export_sparse_budget_outputs,
                )