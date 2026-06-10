"""Training metric sinks for local files and optional Weights & Biases logging."""

import csv
import json
from pathlib import Path
from typing import Any

from etdi.config import TrackingConfig
from etdi.utils import ensure_dir

class MetricTracker:
    """Persist scalar histories for a training run."""

    def __init__(
        self,
        output_dir: Path,
        tracking_config: TrackingConfig,
        run_name: str,
        metadata: dict[str, Any],
        resume: bool = False,
    ) -> None:
    
        self.output_dir = ensure_dir(output_dir)
        self.tracking_config = tracking_config
        self.run_name = run_name
        self.metadata = metadata
        self.rows: list[dict[str, Any]] = []
        self.jsonl_path = self.output_dir / "history.jsonl"
        self.csv_path = self.output_dir / "history.csv"
        self._wandb = None

        if tracking_config.enable_wandb:
            try:
                import wandb

                self._wandb = wandb.init(
                    project=tracking_config.wandb_project,
                    entity=tracking_config.wandb_entity,
                    name=run_name,
                    mode=tracking_config.wandb_mode,
                    config=metadata,
                    reinit=True,
                )
            except Exception:
                self._wandb = None

        if tracking_config.enable_local and resume and self.jsonl_path.exists():
            with self.jsonl_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        self.rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        if tracking_config.enable_local:
            with (self.output_dir / "tracking_meta.json").open("w", encoding="utf-8") as handle:
                json.dump(metadata, handle, indent=2, sort_keys=True)

    def log(self, row: dict[str, Any]) -> None:
        """Append one metric row to every enabled backend."""

        self.rows.append(row)
        if self.tracking_config.enable_local:
            ensure_dir(self.output_dir)
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        if self._wandb is not None:
            self._wandb.log(row)

    def close(self) -> None:
        """Flush local CSV history and finish the remote run if present."""

        if self.tracking_config.enable_local and self.rows:
            ensure_dir(self.output_dir)
            fieldnames = self._csv_fieldnames()
            with self.csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.rows)
        if self._wandb is not None:
            self._wandb.finish()

    def _csv_fieldnames(self) -> list[str]:
        """Preserve first-seen key order across heterogeneous metric rows."""

        ordered: list[str] = []
        seen: set[str] = set()
        for row in self.rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
        return ordered