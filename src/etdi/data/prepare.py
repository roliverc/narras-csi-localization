"""Dataset preprocessing pipeline for converting raw DICHASUS files into ETDI inputs."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from etdi.config import DatasetConfig
from etdi.data.download import ensure_raw_dataset_present
from etdi.utils import ensure_dir, get_tqdm, save_json

RAW_SUBCARRIER_COUNT = 1024

TF_FEATURE_DESCRIPTION = {
    "cfo": "string",
    "csi": "string",
    "gt-interp-age-tachy": "float32",
    "pos-tachy": "string",
    "snr": "string",
    "time": "float32",
}

@dataclass(slots=True)
class ArrayGeometry:
    """Physical array geometry and antenna-to-grid assignments from `spec.json`."""

    positions: list[list[float]]
    up_vectors: list[list[float]]
    right_vectors: list[list[float]]
    normal_vectors: list[list[float]]
    assignments: list[list[list[int]]]

@dataclass(slots=True)
class TrajectoryManifest:
    """Manifest entry describing one processed trajectory on disk."""

    trajectory_id: str
    split: str
    supervision: str
    num_samples: int
    visible_label_fraction: float
    paths: dict[str, str]

def _import_tensorflow():
    """Import TensorFlow lazily because it is needed only for TFRecord decoding."""

    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required only for the preprocessing step because the "
            "official DICHASUS TFRecords store serialized TensorProto values. "
            "Install the optional 'compat' dependency or provide your own "
            "converter before running etdi-prepare."
        ) from exc
    return tf

def _load_geometry(spec_path: Path) -> ArrayGeometry:
    """Load array geometry metadata and derive antenna normal vectors."""

    with spec_path.open("r", encoding="utf-8") as handle:
        spec = json.load(handle)

    positions: list[list[float]] = []
    up_vectors: list[list[float]] = []
    right_vectors: list[list[float]] = []
    normal_vectors: list[list[float]] = []
    assignments: list[list[list[int]]] = []

    for antenna in spec["antennas"]:
        position = [float(value) for value in antenna["location"]]
        up = [float(value) for value in antenna["upvector"]]
        right = [float(value) for value in antenna["rightvector"]]
        normal = np.cross(np.asarray(right, dtype=np.float64), np.asarray(up, dtype=np.float64))
        normal = normal / np.linalg.norm(normal)
        positions.append(position)
        up_vectors.append(up)
        right_vectors.append(right)
        normal_vectors.append(normal.astype(np.float64).tolist())
        assignments.append([[int(index) for index in row] for row in antenna["assignments"]])

    return ArrayGeometry(
        positions=positions,
        up_vectors=up_vectors,
        right_vectors=right_vectors,
        normal_vectors=normal_vectors,
        assignments=assignments,
    )

def _load_offsets(path: Path) -> dict[str, np.ndarray]:
    """Load reference-transmitter phase compensation offsets."""

    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {
        "sto": np.asarray(raw["sto"], dtype=np.float32),
        "cpo": np.asarray(raw["cpo"], dtype=np.float32),
    }

def _compress_subcarriers(csi: np.ndarray, target_subcarriers: int) -> np.ndarray:
    """Downsample CSI in the delay domain and transform it back to frequency space."""

    if target_subcarriers == csi.shape[-1]:
        return csi
    
    time_domain = np.fft.fftshift(
        np.fft.ifft(np.fft.fftshift(csi, axes=-1), axis=-1),
        axes=-1,
    )
    midpoint = csi.shape[-1] // 2
    half_width = target_subcarriers // 2
    compressed = time_domain[..., midpoint - half_width : midpoint + half_width]
    return np.fft.fftshift(
        np.fft.fft(np.fft.fftshift(compressed, axes=-1), axis=-1),
        axes=-1,
    ).astype(np.complex64)

def _apply_phase_slope_correction(csi: np.ndarray) -> np.ndarray:
    """Remove a global common phase slope across subcarriers."""

    shifted = np.fft.fftshift(csi, axes=-1)
    increment = np.angle(np.sum(shifted[:, 1:] * np.conj(shifted[:, :-1])))
    phase = np.exp(-1.0j * increment * np.arange(shifted.shape[-1], dtype=np.float32))
    return (shifted * phase[None, :]).astype(np.complex64)

def _apply_reference_compensation(csi: np.ndarray, offsets: dict[str, np.ndarray]) -> np.ndarray:
    """Apply per-antenna STO/CPO phase compensation from reference measurements."""

    carrier_count = csi.shape[-1]

    subcarrier_phase = (
        2.0
        * np.pi
        * np.arange(carrier_count, dtype=np.float32)
        / float(carrier_count)
    )
    sto_offset = np.outer(offsets["sto"], subcarrier_phase)
    cpo_offset = np.outer(offsets["cpo"], np.ones(carrier_count, dtype=np.float32))
    
    rotation = np.exp(1.0j * (sto_offset + cpo_offset))

    return (csi * rotation).astype(np.complex64)

def _reorder_by_assignments(csi: np.ndarray, assignments: list[list[list[int]]]) -> np.ndarray:
    """Reorder raw antenna CSI into per-array grid layouts expected by the model."""

    per_array = []
    for array_assignment in assignments:
    
    
        rows = [csi[np.asarray(row, dtype=np.int64)] for row in array_assignment]
    
        per_array.append(np.stack(rows, axis=0))
    
    return np.stack(per_array, axis=0).astype(np.complex64)

def _select_visible_indices(num_samples: int, fraction: float) -> np.ndarray:
    """Choose evenly spaced labeled samples for partially supervised trajectories."""

    if fraction <= 0.0:
        return np.zeros(num_samples, dtype=bool)
    
    if fraction >= 1.0:
        return np.ones(num_samples, dtype=bool)
    
    target = max(1, int(round(num_samples * fraction)))
    indices = np.linspace(0, num_samples - 1, num=target, dtype=np.int64)
    visible = np.zeros(num_samples, dtype=bool)
    visible[np.unique(indices)] = True

    return visible

def _read_trajectory(
    tfrecord_path: Path,
    offsets_path: Path,
    geometry: ArrayGeometry,
    target_subcarriers: int | None,
    apply_reference_compensation: bool,
    apply_common_phase_slope_correction: bool,
) -> dict[str, np.ndarray]:
    """Decode one raw TFRecord trajectory and return aligned NumPy arrays."""

    tf = _import_tensorflow()

    offsets = _load_offsets(offsets_path)

    feature_description = {
        "cfo": tf.io.FixedLenFeature([], tf.string, default_value=b""),
        "csi": tf.io.FixedLenFeature([], tf.string, default_value=b""),
        "gt-interp-age-tachy": tf.io.FixedLenFeature([], tf.float32, default_value=0.0),
        "pos-tachy": tf.io.FixedLenFeature([], tf.string, default_value=b""),
        "snr": tf.io.FixedLenFeature([], tf.string, default_value=b""),
        "time": tf.io.FixedLenFeature([], tf.float32, default_value=0.0),
    }

    dataset = tf.data.TFRecordDataset([str(tfrecord_path)])
    csi_list: list[np.ndarray] = []
    position_list: list[np.ndarray] = []
    time_list: list[float] = []
    cfo_list: list[np.ndarray] = []
    snr_list: list[np.ndarray] = []
    interp_age_list: list[float] = []

    for raw_record in dataset:

        parsed = tf.io.parse_single_example(raw_record, feature_description)
        csi_float = tf.io.parse_tensor(parsed["csi"], out_type=tf.float32).numpy()
        
        csi = csi_float[..., 0] + 1.0j * csi_float[..., 1]
        csi = csi.astype(np.complex64)

        if apply_common_phase_slope_correction:
            csi = _apply_phase_slope_correction(csi)

        if apply_reference_compensation:
            csi = _apply_reference_compensation(csi, offsets)

        if target_subcarriers is not None:
            csi = _compress_subcarriers(csi, target_subcarriers)


        csi = _reorder_by_assignments(csi, geometry.assignments)


        position = tf.io.parse_tensor(parsed["pos-tachy"], out_type=tf.float64).numpy()
        cfo = tf.io.parse_tensor(parsed["cfo"], out_type=tf.float32).numpy()
        snr = tf.io.parse_tensor(parsed["snr"], out_type=tf.float32).numpy()
        interp_age = float(parsed["gt-interp-age-tachy"].numpy())
        timestamp = float(parsed["time"].numpy())

        csi_list.append(csi)
        position_list.append(position.astype(np.float32))
        cfo_list.append(cfo.astype(np.float32))
        snr_list.append(snr.astype(np.float32))
        interp_age_list.append(interp_age)
        time_list.append(timestamp)

    return {
        "csi": np.stack(csi_list, axis=0).astype(np.complex64),
        "positions": np.stack(position_list, axis=0).astype(np.float32),
        "time": np.asarray(time_list, dtype=np.float32),
        "cfo": np.stack(cfo_list, axis=0).astype(np.float32),
        "snr": np.stack(snr_list, axis=0).astype(np.float32),
        "interp_age": np.asarray(interp_age_list, dtype=np.float32),
    }

def _uses_explicit_supervision(config: DatasetConfig) -> bool:
    """Return whether the config separates labeled and unlabeled train trajectories."""

    return bool(config.labeled_train_trajectories or config.unlabeled_train_trajectories)

def _assignment_for_trajectory(trajectory_id: str, config: DatasetConfig) -> tuple[str, str]:
    """Map a trajectory id to its split and supervision role."""

    if _uses_explicit_supervision(config):
        if trajectory_id in config.labeled_train_trajectories:
            return "train", "labeled"
        if trajectory_id in config.unlabeled_train_trajectories:
            return "train", "unlabeled"
    elif trajectory_id in config.train_trajectories:
        return "train", "mixed"
    if trajectory_id in config.val_trajectories:
        return "val", "labeled" if _uses_explicit_supervision(config) else "mixed"
    if trajectory_id in config.test_trajectories:
        return "test", "labeled" if _uses_explicit_supervision(config) else "mixed"
    raise KeyError(f"Trajectory {trajectory_id} is not assigned to train/val/test.")

def _build_visible_label_mask(
    num_samples: int,
    supervision: str,
    config: DatasetConfig,
) -> np.ndarray:
    """Build the label-visibility mask used during localization supervision."""

    if _uses_explicit_supervision(config):
        if supervision == "labeled":
            return np.ones(num_samples, dtype=bool)
        if supervision == "unlabeled":
            return np.zeros(num_samples, dtype=bool)
        raise ValueError(f"Unsupported supervision mode: {supervision}")
    
    return _select_visible_indices(num_samples=num_samples, fraction=config.visible_label_fraction)

def _compute_standardization_stats(
    processed_dir: Path,
    manifests: list[TrajectoryManifest],
    geometry: ArrayGeometry,
    per_component: bool,
) -> dict[str, Any]:
    """Estimate dataset normalization statistics from training trajectories only."""

    train_ids = [manifest.trajectory_id for manifest in manifests if manifest.split == "train"]

    # load their csi.npy records
    train_csi = []
    for trajectory_id in train_ids:
        path = processed_dir / trajectory_id / "csi.npy"
        train_csi.append(np.load(path, mmap_mode="r"))

    # concatenate along the time dimension
    concatenated = np.concatenate(train_csi, axis=0)

    # split complex CSI into real and imaginary channels
    stacked = np.stack([concatenated.real, concatenated.imag], axis=-1)

    if per_component:
        mean = stacked.mean(axis=(0, 2, 3, 4), keepdims=False)
        std = stacked.std(axis=(0, 2, 3, 4), keepdims=False)
    else:
        mean = stacked.mean(axis=(0, 2, 3, 4, 5), keepdims=False)
        std = stacked.std(axis=(0, 2, 3, 4, 5), keepdims=False)

    std = np.maximum(std, 1e-6)

    return {
        "per_component": per_component,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "num_arrays": len(geometry.positions),
    }

def _flatten_array_csi(csi: np.ndarray) -> np.ndarray:
    """Flatten each array grid into an antenna dimension for graph construction."""

    return csi.reshape(csi.shape[0], csi.shape[1], -1, csi.shape[-1])

def _compute_teacher_graph(csi: np.ndarray, neighbors: int) -> tuple[np.ndarray, np.ndarray]:
    """Build nearest-neighbor supervision targets from covariance similarity."""

    flattened = _flatten_array_csi(csi)

    sample_count, array_count, antenna_count, carrier_count = flattened.shape

    effective_neighbors = min(neighbors, max(sample_count - 1, 1))

    covariance = np.einsum(
        "nraf,nrbf->nrab",
        flattened,
        np.conj(flattened),
        optimize=True,
    )

    csi_norm = np.linalg.norm(flattened, axis=(2, 3), keepdims=True)
    
    covariance = covariance / np.maximum(csi_norm**2, 1e-8)

    covariance_flat = covariance.reshape(sample_count, array_count, antenna_count * antenna_count)

    covariance_norm = np.linalg.norm(covariance_flat, axis=-1)
    
    neighbor_indices = np.full((sample_count, neighbors), fill_value=-1, dtype=np.int64)
    neighbor_distances = np.full((sample_count, neighbors), fill_value=np.inf, dtype=np.float32)
    
    chunk_size = min(128, max(16, sample_count))

    # for each chunk:
    for start in range(0, sample_count, chunk_size):

        stop = min(sample_count, start + chunk_size)

        chunk_similarity = np.zeros((stop - start, sample_count), dtype=np.float32)

        for array_index in range(array_count):
            lhs = covariance_flat[start:stop, array_index]
            rhs = covariance_flat[:, array_index]

            numerator = np.abs(lhs @ np.conj(rhs).T)

            denominator = (
                covariance_norm[start:stop, array_index][:, None]
                * covariance_norm[:, array_index][None, :]
            )

            chunk_similarity += numerator / np.maximum(denominator, 1e-8)
        
        distances = 1.0 - chunk_similarity / float(array_count)

        row_indices = np.arange(start, stop, dtype=np.int64) - start
        distances[row_indices, np.arange(start, stop, dtype=np.int64)] = np.inf
        if sample_count == 1:
            continue

        unsorted = np.argpartition(distances, kth=effective_neighbors - 1, axis=1)[:, :effective_neighbors]

        unsorted_distances = np.take_along_axis(distances, unsorted, axis=1)

        order = np.argsort(unsorted_distances, axis=1)

        chunk_neighbors = np.take_along_axis(unsorted, order, axis=1)
        chunk_distances = np.take_along_axis(unsorted_distances, order, axis=1)

        neighbor_indices[start:stop, :effective_neighbors] = chunk_neighbors
        neighbor_distances[start:stop, :effective_neighbors] = chunk_distances.astype(np.float32)

    return neighbor_indices, neighbor_distances

def prepare_dataset(config: DatasetConfig) -> None:
    """Prepare raw DICHASUS trajectories into ETDI-ready NumPy artifacts."""

    ensure_raw_dataset_present(config)

    processed_dir = ensure_dir(config.processed_dir)
    raw_dir = config.raw_dir

    # Load geometry
    geometry = _load_geometry(raw_dir / "spec.json")
    tqdm = get_tqdm()

    # Loop over all configured trajectories
    manifests: list[TrajectoryManifest] = []
    for trajectory_id in tqdm(config.trajectory_ids, desc="Preprocessing trajectories", leave=True):
        
        # Determine output directory
        trajectory_dir = ensure_dir(processed_dir / trajectory_id)

        # Determine split and supervision
        split, supervision = _assignment_for_trajectory(trajectory_id, config)

        # Locate raw files: TFRecord & offsets JSON
        tfrecord_path = raw_dir / f"dichasus-{trajectory_id}.tfrecords"
        offsets_path = raw_dir / f"reftx-offsets-dichasus-{trajectory_id}.json"

        # Read and preprocess the trajectory
        arrays = _read_trajectory(
            tfrecord_path=tfrecord_path,
            offsets_path=offsets_path,
            geometry=geometry,
            target_subcarriers=config.target_subcarriers,
            apply_reference_compensation=config.apply_reference_compensation,
            apply_common_phase_slope_correction=config.apply_common_phase_slope_correction,
        )
        # Build visible label mask
        visible = _build_visible_label_mask(
            num_samples=arrays["positions"].shape[0],
            supervision=supervision,
            config=config,
        )

        # Save arrays as Numpy serialized files
        np.save(trajectory_dir / "csi.npy", arrays["csi"])
        np.save(trajectory_dir / "positions.npy", arrays["positions"])
        np.save(trajectory_dir / "time.npy", arrays["time"])
        np.save(trajectory_dir / "cfo.npy", arrays["cfo"])
        np.save(trajectory_dir / "snr.npy", arrays["snr"])
        np.save(trajectory_dir / "interp_age.npy", arrays["interp_age"])
        np.save(trajectory_dir / "visible_label_mask.npy", visible)

        # Create manifest entry containing the metadata and relative paths
        manifest = TrajectoryManifest(
            trajectory_id=trajectory_id,
            split=split,
            supervision=supervision,
            num_samples=int(arrays["positions"].shape[0]),
            visible_label_fraction=float(np.mean(visible)),
            paths={
                "csi": str((trajectory_dir / "csi.npy").relative_to(processed_dir)),
                "positions": str((trajectory_dir / "positions.npy").relative_to(processed_dir)),
                "time": str((trajectory_dir / "time.npy").relative_to(processed_dir)),
                "cfo": str((trajectory_dir / "cfo.npy").relative_to(processed_dir)),
                "snr": str((trajectory_dir / "snr.npy").relative_to(processed_dir)),
                "interp_age": str((trajectory_dir / "interp_age.npy").relative_to(processed_dir)),
                "visible_label_mask": str(
                    (trajectory_dir / "visible_label_mask.npy").relative_to(processed_dir)
                ),
            },
        )
        manifests.append(manifest)

    # Compute the standardization statistics using only train trajectories
    # then write to file standardization.json
    stats = _compute_standardization_stats(
        processed_dir=processed_dir,
        manifests=manifests,
        geometry=geometry,
        per_component=config.standardize_per_component,
    )
    save_json(processed_dir / "standardization.json", stats)

    for manifest in tqdm(manifests, desc="Building teacher graphs", leave=True):
        if manifest.split != "train":
            continue
        trajectory_dir = processed_dir / manifest.trajectory_id
        # load csi
        csi = np.load(trajectory_dir / "csi.npy", mmap_mode="r")
        # compute neighbor graph
        neighbor_indices, neighbor_distances = _compute_teacher_graph(
            csi=np.asarray(csi),
            neighbors=config.teacher_neighbors,
        )
        # save the neighbors and distances graphs files
        # and add their path to the manifest file
        np.save(trajectory_dir / "teacher_neighbors.npy", neighbor_indices)
        np.save(trajectory_dir / "teacher_distances.npy", neighbor_distances)
        manifest.paths["teacher_neighbors"] = str(
            (trajectory_dir / "teacher_neighbors.npy").relative_to(processed_dir)
        )
        manifest.paths["teacher_distances"] = str(
            (trajectory_dir / "teacher_distances.npy").relative_to(processed_dir)
        )

    payload = {
        "geometry": asdict(geometry),
        "config": {
            "raw_dir": str(config.raw_dir),
            "processed_dir": str(config.processed_dir),
            "trajectory_ids": list(config.trajectory_ids),
            "train_trajectories": list(config.train_trajectories),
            "val_trajectories": list(config.val_trajectories),
            "test_trajectories": list(config.test_trajectories),
            "labeled_train_trajectories": list(config.labeled_train_trajectories),
            "unlabeled_train_trajectories": list(config.unlabeled_train_trajectories),
            "visible_label_fraction": config.visible_label_fraction,
            "target_subcarriers": config.target_subcarriers,
            "apply_reference_compensation": config.apply_reference_compensation,
            "apply_common_phase_slope_correction": config.apply_common_phase_slope_correction,
            "teacher_neighbors": config.teacher_neighbors,
        },
        "trajectories": [asdict(manifest) for manifest in manifests],
    }
    save_json(processed_dir / "manifest.json", payload)