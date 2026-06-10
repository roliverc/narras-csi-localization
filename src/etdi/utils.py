"""Small filesystem, serialization, and reproducibility helpers used across ETDI."""

import csv
import json
import math
import random
from pathlib import Path
from typing import Any

def ensure_dir(path: Path) -> Path:
    """Create `path` and any missing parents, then return the same path."""

    path.mkdir(parents=True, exist_ok=True)
    return path

def _sanitize_json_payload(payload: Any) -> Any:
    """Replace non-finite floats with `None` so saved JSON stays standards-compliant."""

    if isinstance(payload, float):
        return payload if math.isfinite(payload) else None
    if isinstance(payload, dict):
        return {key: _sanitize_json_payload(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_sanitize_json_payload(value) for value in payload]
    if isinstance(payload, tuple):
        return [_sanitize_json_payload(value) for value in payload]
    return payload

def save_json(path: Path, payload: Any) -> None:
    """Serialize a JSON payload with stable formatting."""

    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            _sanitize_json_payload(payload),
            handle,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )

def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of homogeneous dictionaries to CSV."""

    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        if not rows:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def set_random_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch when those libraries are available."""

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

def get_tqdm():
    """Return `tqdm.auto.tqdm` when installed, else a no-op passthrough."""

    try:
        from tqdm.auto import tqdm

        return tqdm
    except ImportError:
        def _passthrough(iterable=None, **_: Any):
            return iterable

        return _passthrough