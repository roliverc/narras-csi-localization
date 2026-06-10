"""Generate the reported NARRAS tables and localization-error figures."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

from etdi.config import ExperimentConfig
from etdi.metrics import continuity, summarize_activity, trustworthiness
from etdi.utils import ensure_dir, save_csv, save_json

METHOD_LABELS = {
    "dense_reference": "DRR",
    "uniform_random": "URR",
    "received_power": "RPT",
    "latent_drift": "LDT",
    "linear_projection_drift": "LP+DT",
    "localization_only": "LO",
    "etdi_stateless": "ETDI-Stateless",
    "etdi_ema": "ETDI-EMA",
    "etdi_rnt": "ETDI-RNT",
    "etdi_rnt_cc0": "ETDI-RNT (cc=0)",
}

METHOD_ORDER = [
    "uniform_random",
    "received_power",
    "latent_drift",
    "linear_projection_drift",
    "localization_only",
    "etdi_stateless",
    "etdi_ema",
    "etdi_rnt",
    "etdi_rnt_cc0",
    "dense_reference",
]

PLOT_STYLE_ORDER = [
    "narras",
    "etdi_rnt_cc0",
    "etdi_stateless_cc1",
    "etdi_ema_cc1",
    "urr",
    "rpt",
    "ldt",
    "lpdt",
    "dense_cc1",
    "dense_cc0",
    "dense_lpdt",
]
CDF_X_TICKS = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
CDF_REFERENCE_LABEL_SCALE = 0.90
CDF_SIDE_LEGEND_GRAPH_LEFT = 0.44
CDF_SIDE_LEGEND_GRAPH_RIGHT = 0.995
CDF_SIDE_LEGEND_ANCHOR_X = 0.370
CDF_SIDE_LEGEND_RC = {
    "font.size": 9.6,
    "axes.labelsize": 10.2,
    "axes.titlesize": 10.4,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
}
PAIR_BUDGETS = [(1, 2), (1, 3), (2, 3)]
SPATIAL_FILL_PASSES = 3

@dataclass(frozen=True)
class MethodStyle:
    key: str
    label: str
    color: str
    marker: str
    linestyle: str
    linewidth: float = 1.7
    alpha: float = 0.95
    zorder: int = 3

@dataclass(frozen=True)
class CdfSeries:
    method: str
    label: str
    panel_budget: int
    source_budget: int | None
    source_kind: str
    path: Path
    errors: np.ndarray

@dataclass(frozen=True)
class SpatialMedeGrid:
    budget: int
    path: Path
    positions: np.ndarray
    mede_grid: np.ndarray
    filled_mede_grid: np.ndarray
    fill_mask: np.ndarray
    count_grid: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    sample_mede: float
    sample_r50: float
    sample_r90: float

METHOD_STYLES = {
    "narras": MethodStyle(
        key="narras",
        label="NARRAS (ETDI-RNT, cc=1)",
        color="#111111",
        marker="o",
        linestyle="-",
        linewidth=2.5,
        alpha=1.0,
        zorder=8,
    ),
    "etdi_rnt_cc0": MethodStyle(
        key="etdi_rnt_cc0",
        label="ETDI-RNT (cc=0)",
        color="#D55E00",
        marker="s",
        linestyle="-",
        linewidth=1.8,
        zorder=6,
    ),
    "etdi_stateless_cc1": MethodStyle(
        key="etdi_stateless_cc1",
        label="ETDI-Stateless (cc=1)",
        color="#0072B2",
        marker="D",
        linestyle="-",
        linewidth=1.8,
        zorder=6,
    ),
    "etdi_ema_cc1": MethodStyle(
        key="etdi_ema_cc1",
        label="ETDI-EMA (cc=1)",
        color="#009E73",
        marker="^",
        linestyle="-",
        linewidth=1.8,
        zorder=6,
    ),
    "urr": MethodStyle(
        key="urr",
        label="URR",
        color="#7A7A7A",
        marker="v",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        zorder=4,
    ),
    "rpt": MethodStyle(
        key="rpt",
        label="RPT",
        color="#CC79A7",
        marker="P",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        zorder=4,
    ),
    "ldt": MethodStyle(
        key="ldt",
        label="LDT",
        color="#E69F00",
        marker="X",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        zorder=4,
    ),
    "lpdt": MethodStyle(
        key="lpdt",
        label="LP+DT",
        color="#56B4E9",
        marker="h",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        zorder=4,
    ),
    "dense_cc1": MethodStyle(
        key="dense_cc1",
        label="Dense cc=1",
        color="#111111",
        marker="*",
        linestyle=":",
        linewidth=1.4,
        alpha=0.88,
        zorder=10,
    ),
    "dense_cc0": MethodStyle(
        key="dense_cc0",
        label="Dense cc=0",
        color="#4D4D4D",
        marker="*",
        linestyle=":",
        linewidth=1.4,
        alpha=0.88,
        zorder=10,
    ),
    "dense_lpdt": MethodStyle(
        key="dense_lpdt",
        label="Dense LP+DT",
        color="#1C7DA6",
        marker="*",
        linestyle=":",
        linewidth=1.4,
        alpha=0.88,
        zorder=10,
    ),
}

def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)

def _load_bundle(path: Path) -> Any:
    return np.load(path, allow_pickle=True)

def _summary_method_label(summary: dict[str, Any]) -> str:
    display_name = summary.get("method_display_name")
    if isinstance(display_name, str) and display_name.strip():
        return display_name
    method = str(summary["method"])
    return METHOD_LABELS.get(method, method)

def _budget_display_label(budget: int | None) -> str:
    return "dense" if budget is None else f"K<={int(budget)}"

def _geometry_enabled(summary: dict[str, Any]) -> bool:
    method = str(summary.get("method", ""))
    if method == "dense_reference":
        return True
    return float(summary.get("lambda_cc", 0.0) or 0.0) > 0.0

def _geometry_headers(config: ExperimentConfig) -> list[str]:
    headers = ["Method", "Budget", "MeanActivity"]
    headers.extend(f"T{k}" for k in config.evaluation.trustworthiness_neighbors)
    headers.extend(f"C{k}" for k in config.evaluation.continuity_neighbors)
    headers.append("MEDE")
    return headers

def _format_optional(value: float | None, precision: int) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.{precision}f}"

def _grid_mean_array(grid: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [[np.nan if value is None else float(value) for value in row] for row in grid["mean"]],
        dtype=np.float64,
    )

def _grid_to_rows(grid: dict[str, Any], *, budget: int, method: str, label: str) -> list[dict[str, Any]]:
    rows = []
    means = grid.get("mean", [])
    counts = grid.get("count", [])
    for y_index, row in enumerate(means):
        for x_index, value in enumerate(row):
            count = counts[y_index][x_index] if y_index < len(counts) and x_index < len(counts[y_index]) else 0
            rows.append(
                {
                    "method": method,
                    "label": label,
                    "budget": budget,
                    "x_bin": x_index,
                    "y_bin": y_index,
                    "mean_error": None if value is None else float(value),
                    "count": int(count),
                }
            )
    return rows

def _backfill_activity_metrics(
    metrics: dict[str, Any],
    bundle_path: Path,
    target_budget: int,
    config: ExperimentConfig,
) -> dict[str, Any]:
    activity_metrics = dict(metrics.get("activity", {}))
    required = {"mean_activity", "std_activity", "budget_gap", "null_report_probability"}
    if required.issubset(activity_metrics.keys()) or not bundle_path.exists():
        return metrics

    bundle = _load_bundle(bundle_path)
    merged = dict(metrics)
    merged["activity"] = {
        **summarize_activity(
            bundle["activity"],
            target_budget=target_budget,
            lower_margin=config.evaluation.activity_band_lower_margin,
            upper_margin=config.evaluation.activity_band_upper_margin,
        ),
        **activity_metrics,
    }
    return merged

def _backfill_geometry_metrics(metrics: dict[str, Any], bundle_path: Path, config: ExperimentConfig) -> dict[str, Any]:
    geometry = dict(metrics.get("geometry", {}))
    required = {
        *[f"trustworthiness_{k}" for k in config.evaluation.trustworthiness_neighbors],
        *[f"continuity_{k}" for k in config.evaluation.continuity_neighbors],
    }
    if required.issubset(geometry.keys()) or not bundle_path.exists():
        return metrics

    bundle = _load_bundle(bundle_path)
    position = np.asarray(bundle["position"], dtype=np.float64)
    chart = np.asarray(bundle["chart"], dtype=np.float64)
    if position.size == 0 or chart.size == 0:
        return metrics

    recomputed = {
        f"trustworthiness_{k}": trustworthiness(position, chart, k)
        for k in config.evaluation.trustworthiness_neighbors
    }
    recomputed.update(
        {f"continuity_{k}": continuity(position, chart, k) for k in config.evaluation.continuity_neighbors}
    )
    merged = dict(metrics)
    merged["geometry"] = {**recomputed, **geometry}
    return merged

def _collect_records(runs_dir: Path, config: ExperimentConfig) -> list[dict[str, Any]]:
    records = []
    for summary_path in runs_dir.rglob("summary.json"):
        run_dir = summary_path.parent
        summary = _load_json(summary_path)
        budget = summary.get("budget")
        helper_dense = bool(summary.get("helper_dense", False))
        if budget is None and not helper_dense:
            continue
        target_budget = int(budget) if budget is not None else int(summary.get("target_budget", 4))

        selection_source = str(summary.get("selection_split", "val"))
        selection_metrics_path = run_dir / f"{selection_source}_metrics.json"
        selection_bundle_path = run_dir / f"{selection_source}_bundle.npz"
        if not selection_metrics_path.exists():
            if (run_dir / "val_metrics.json").exists():
                selection_source = "val"
                selection_metrics_path = run_dir / "val_metrics.json"
                selection_bundle_path = run_dir / "val_bundle.npz"
            else:
                selection_source = "selection"
                selection_metrics_path = run_dir / "selection_metrics.json"
                selection_bundle_path = run_dir / "selection_bundle.npz"
        test_metrics_path = run_dir / "test_metrics.json"
        if not selection_metrics_path.exists() or not test_metrics_path.exists():
            continue

        val_metrics = _backfill_activity_metrics(
            _load_json(selection_metrics_path), selection_bundle_path, target_budget, config
        )
        val_metrics = _backfill_geometry_metrics(val_metrics, selection_bundle_path, config)
        test_metrics = _backfill_activity_metrics(
            _load_json(test_metrics_path), run_dir / "test_bundle.npz", target_budget, config
        )
        test_metrics = _backfill_geometry_metrics(test_metrics, run_dir / "test_bundle.npz", config)
        records.append(
            {
                "path": str(run_dir),
                "summary": summary,
                "val_metrics": val_metrics,
                "selection_source": selection_source,
                "test_metrics": test_metrics,
            }
        )
    return records

def _aggregation_method_key(summary: dict[str, Any]) -> str:
    method = str(summary["method"])
    if method == "etdi_rnt" and _lambda_cc(summary) == 0.0:
        return "etdi_rnt_cc0"
    return method

def _aggregate_method_label(method_key: str, summary: dict[str, Any]) -> str:
    if method_key in METHOD_LABELS:
        return METHOD_LABELS[method_key]
    return _summary_method_label(summary)

def _group_records(records: list[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        summary = record["summary"]
        if summary.get("budget") is None:
            continue
        grouped[(_aggregation_method_key(summary), int(summary["budget"]))].append(record)
    return grouped

def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")

def _aggregate_records(records: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, Any]]:
    aggregated = {}
    for key, group in _group_records(records).items():
        test_group = [record["test_metrics"] for record in group]
        summary = group[0]["summary"]
        geometry_keys = set()
        for metrics in test_group:
            geometry_keys.update(metrics.get("geometry", {}).keys())
        geometry_keys = {
            key_name
            for key_name in geometry_keys
            if key_name.startswith("trustworthiness_") or key_name.startswith("continuity_")
        }
        aggregated[key] = {
            "method": key[0],
            "label": _aggregate_method_label(key[0], summary),
            "budget": key[1],
            "budget_label": str(summary.get("budget_display_name", _budget_display_label(key[1]))),
            "seed_count": len(group),
            "geometry_enabled": _geometry_enabled(summary),
            "paths": [record["path"] for record in group],
            "test": {
                "mean_error": _mean([entry["localization"]["mean_error"] for entry in test_group]),
                "median_error": _mean([entry["localization"]["median_error"] for entry in test_group]),
                "p90_error": _mean([entry["localization"]["p90_error"] for entry in test_group]),
                "mean_activity": _mean([entry["activity"]["mean_activity"] for entry in test_group]),
                "std_activity": _mean([entry["activity"]["std_activity"] for entry in test_group]),
            },
            "geometry": {
                key_name: _mean(
                    [entry.get("geometry", {}).get(key_name, float("nan")) for entry in test_group]
                )
                for key_name in sorted(geometry_keys)
            },
        }
    return aggregated

def _save_figure(fig: plt.Figure, base_path: Path, dpi: int) -> None:
    ensure_dir(base_path.parent)
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

def _save_existing_figure(fig: plt.Figure, base_path: Path, dpi: int) -> None:
    ensure_dir(base_path.parent)
    fig.savefig(base_path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".svg"), bbox_inches="tight")

def _jsonify_grid(values: np.ndarray) -> list[list[float | None]]:
    return [[None if not np.isfinite(value) else float(value) for value in row] for row in values]

def _decimal_tick(value: float, _position: int | None = None) -> str:
    if value <= 0.0 or not np.isfinite(value):
        return ""
    if value < 1.0:
        return f"{value:.1f}"
    if value < 10.0 and not float(value).is_integer():
        return f"{value:.1f}"
    return f"{value:g}"

def _configure_matplotlib() -> None:
    has_external_tex = shutil.which("latex") is not None and shutil.which("dvipng") is not None
    rc: dict[str, Any] = {
        "text.usetex": bool(has_external_tex),
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "mathtext.rm": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.2,
        "legend.fontsize": 6.7,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "figure.titlesize": 8.2,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    if has_external_tex:
        rc["text.latex.preamble"] = r"\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}"
    plt.rcParams.update(rc)

def _write_table_files(base_path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    ensure_dir(base_path.parent)
    save_json(base_path.with_suffix(".json"), {"headers": headers, "rows": rows})
    save_csv(base_path.with_suffix(".csv"), [dict(zip(headers, row, strict=False)) for row in rows])
    row_end = " " + chr(92) + chr(92)
    latex_lines = [chr(92) + "begin{tabular}{" + "l" * len(headers) + "}", chr(92) + "toprule"]
    latex_lines.append(" & ".join(headers) + row_end)
    latex_lines.append(chr(92) + "midrule")
    for row in rows:
        latex_lines.append(" & ".join(str(value) for value in row) + row_end)
    latex_lines.append(chr(92) + "bottomrule")
    latex_lines.append(chr(92) + "end{tabular}")
    base_path.with_suffix(".tex").write_text("\n".join(latex_lines), encoding="utf-8")

def _ordered_entries(aggregated: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for method in METHOD_ORDER:
        entries = [entry for entry in aggregated.values() if entry["method"] == method]
        rows.extend(sorted(entries, key=lambda item: item["budget"]))
    return rows

def _write_results_table(aggregated: dict[tuple[str, int], dict[str, Any]], output_dir: Path) -> None:
    rows = []
    for entry in _ordered_entries(aggregated):
        rows.append(
            [
                entry["label"],
                entry["budget_label"],
                f"{entry['test']['mean_activity']:.3f}",
                f"{entry['test']['std_activity']:.3f}",
                f"{entry['test']['mean_error']:.4f}",
                f"{entry['test']['median_error']:.4f}",
                f"{entry['test']['p90_error']:.4f}",
            ]
        )
    _write_table_files(
        output_dir / "table_results",
        ["Method", "Budget", "MeanActivity", "StdActivity", "MEDE", "R50", "R90"],
        rows,
    )

def _write_geometry_table(
    aggregated: dict[tuple[str, int], dict[str, Any]],
    config: ExperimentConfig,
    output_dir: Path,
) -> None:
    rows = []
    for entry in _ordered_entries(aggregated):
        if not entry["geometry_enabled"]:
            continue
        row = [entry["label"], entry["budget_label"], _format_optional(entry["test"]["mean_activity"], 3)]
        row.extend(
            _format_optional(entry["geometry"].get(f"trustworthiness_{k}"), 4)
            for k in config.evaluation.trustworthiness_neighbors
        )
        row.extend(
            _format_optional(entry["geometry"].get(f"continuity_{k}"), 4)
            for k in config.evaluation.continuity_neighbors
        )
        row.append(f"{entry['test']['mean_error']:.4f}")
        rows.append(row)
    _write_table_files(output_dir / "table_geometry", _geometry_headers(config), rows)

def _lambda_cc(summary: dict[str, Any]) -> float:
    return float(summary.get("lambda_cc", 0.0) or 0.0)

def _is_dense_record(record: dict[str, Any]) -> bool:
    summary = record["summary"]
    return bool(summary.get("helper_dense", False)) or str(summary.get("method")) == "dense_reference"

def _style_key_for_summary(summary: dict[str, Any]) -> str | None:
    method = str(summary.get("method", ""))
    lambda_cc = _lambda_cc(summary)
    if bool(summary.get("helper_dense", False)):
        if method in {"etdi_rnt", "dense_reference"}:
            return "dense_cc1" if lambda_cc > 0.0 else "dense_cc0"
        if method == "linear_projection_drift":
            return "dense_lpdt"
    if method == "etdi_rnt":
        return "narras" if lambda_cc > 0.0 else "etdi_rnt_cc0"
    if method == "localization_only":
        return "etdi_rnt_cc0"
    if method == "etdi_stateless":
        return "etdi_stateless_cc1"
    if method == "etdi_ema":
        return "etdi_ema_cc1"
    if method == "uniform_random":
        return "urr"
    if method == "received_power":
        return "rpt"
    if method == "latent_drift":
        return "ldt"
    if method == "linear_projection_drift":
        return "lpdt"
    if method == "dense_reference":
        return "dense_cc1" if lambda_cc > 0.0 else "dense_cc0"
    return None

def _record_sort_key(record: dict[str, Any]) -> tuple[str, str]:
    summary = record["summary"]
    return (str(summary.get("checkpoint_role", "")), str(record["path"]))

def _records_for_style_budget(records: list[dict[str, Any]], style_key: str, budget: int) -> list[dict[str, Any]]:
    if style_key == "etdi_rnt_cc0":
        explicit = [
            record
            for record in records
            if str(record["summary"].get("method")) == "etdi_rnt"
            and not _is_dense_record(record)
            and record["summary"].get("budget") is not None
            and _lambda_cc(record["summary"]) == 0.0
            and int(record["summary"]["budget"]) == budget
        ]
        if explicit:
            return sorted(explicit, key=_record_sort_key)

    matches = [
        record
        for record in records
        if _style_key_for_summary(record["summary"]) == style_key
        and not _is_dense_record(record)
        and int(record["summary"]["budget"]) == budget
    ]
    return sorted(matches, key=_record_sort_key)

def _dense_records_for_style(records: list[dict[str, Any]], style_key: str) -> list[dict[str, Any]]:
    matches = [
        record
        for record in records
        if _style_key_for_summary(record["summary"]) == style_key and _is_dense_record(record)
    ]
    return sorted(matches, key=_record_sort_key)

def _localization_distances(run_dir: Path) -> np.ndarray:
    bundle_path = run_dir / "test_bundle.npz"
    if not bundle_path.exists():
        return np.empty(0, dtype=np.float64)
    bundle = _load_bundle(bundle_path)
    prediction = np.asarray(bundle["prediction"], dtype=np.float64)
    position = np.asarray(bundle["position"], dtype=np.float64)
    if prediction.size == 0 or position.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.linalg.norm(prediction - position, axis=-1)

def _cdf_series_for_budget(records: list[dict[str, Any]], budget: int) -> list[CdfSeries]:
    series = []
    for style_key in PLOT_STYLE_ORDER:
        style = METHOD_STYLES[style_key]
        source_kind = "dense" if style_key.startswith("dense_") else "sparse"
        record_group = (
            _dense_records_for_style(records, style_key)
            if source_kind == "dense"
            else _records_for_style_budget(records, style_key, budget)
        )
        if not record_group:
            continue
        pooled = [_localization_distances(Path(record["path"])) for record in record_group]
        pooled = [item for item in pooled if item.size]
        if not pooled:
            continue
        source_budget = None if source_kind == "dense" else budget
        series.append(
            CdfSeries(
                method=style_key,
                label=style.label,
                panel_budget=budget,
                source_budget=source_budget,
                source_kind=source_kind,
                path=Path(record_group[0]["path"]),
                errors=np.sort(np.concatenate(pooled, axis=0)),
            )
        )
    return series

def _cdf_xlim(series: list[CdfSeries]) -> tuple[float, float]:
    positive_minima = [float(item.errors[item.errors > 0.0][0]) for item in series if np.any(item.errors > 0.0)]
    maxima = [float(item.errors[-1]) for item in series if item.errors.size]
    min_x = max(0.05, min(positive_minima) * 0.8) if positive_minima else 0.05
    max_x = max(maxima) * 1.05 if maxima else 1.0
    return min_x, max_x

def _apply_cdf_axis_format(axis: plt.Axes, xlim: tuple[float, float], show_ylabel: bool) -> None:
    axis.set_xscale("log")
    axis.set_xlim(*xlim)
    axis.set_ylim(0.0, 1.0)
    axis.xaxis.set_major_locator(FixedLocator([tick for tick in CDF_X_TICKS if xlim[0] <= tick <= xlim[1]]))
    axis.xaxis.set_major_formatter(FuncFormatter(_decimal_tick))
    axis.xaxis.set_minor_formatter(FuncFormatter(lambda _value, _position: ""))
    axis.set_xlabel(r"Localization distance threshold, $R_q$ (m)")
    if show_ylabel:
        axis.set_ylabel(r"Fraction with distance $\leq R_q$")
    axis.axhline(0.5, color="#555555", linestyle=":", linewidth=0.8, alpha=0.55)
    axis.axhline(0.9, color="#555555", linestyle=":", linewidth=0.8, alpha=0.55)
    axis.text(
        0.012,
        0.515,
        r"$R_{50}$",
        transform=axis.transAxes,
        fontsize=plt.rcParams["font.size"] * CDF_REFERENCE_LABEL_SCALE,
        color="#444444",
    )
    axis.text(
        0.012,
        0.915,
        r"$R_{90}$",
        transform=axis.transAxes,
        fontsize=plt.rcParams["font.size"] * CDF_REFERENCE_LABEL_SCALE,
        color="#444444",
    )
    axis.grid(True, which="major", alpha=0.25, linewidth=0.65)
    axis.grid(True, which="minor", axis="x", alpha=0.12, linewidth=0.45)

def _plot_cdf_panel(
    axis: plt.Axes,
    series: list[CdfSeries],
    title: str,
    xlim: tuple[float, float],
    show_ylabel: bool,
) -> list[matplotlib.lines.Line2D]:
    handles = []
    for item in series:
        if item.errors.size == 0:
            continue
        style = METHOD_STYLES[item.method]
        cdf = np.arange(1, item.errors.size + 1, dtype=np.float64) / float(item.errors.size)
        positive = item.errors[item.errors > 0.0]
        floor = max(0.5 * xlim[0], float(positive[0]) if positive.size else xlim[0])
        x_values = np.maximum(item.errors, floor)
        markevery = max(item.errors.size // 14, 1)
        (line,) = axis.plot(
            x_values,
            cdf,
            color=style.color,
            linestyle=style.linestyle,
            linewidth=style.linewidth if item.source_kind == "sparse" else 1.25,
            marker=style.marker,
            markevery=markevery,
            markersize=3.2 if item.source_kind == "sparse" else 4.2,
            markerfacecolor="white" if item.method != "narras" else style.color,
            markeredgecolor=style.color,
            markeredgewidth=0.7,
            alpha=style.alpha if item.source_kind == "sparse" else 0.72,
            label=item.label,
            zorder=style.zorder,
        )
        handles.append(line)
    axis.set_title(title)
    _apply_cdf_axis_format(axis, xlim=xlim, show_ylabel=show_ylabel)
    return handles

def _plot_cdf_pair_vertical_side_legend(
    left_series: list[CdfSeries],
    right_series: list[CdfSeries],
    left_budget: int,
    right_budget: int,
    xlim: tuple[float, float],
) -> tuple[plt.Figure, list[plt.Axes], list[matplotlib.lines.Line2D]]:
    fig = plt.figure(figsize=(7.16, 3.75))
    gs = fig.add_gridspec(
        2,
        1,
        left=CDF_SIDE_LEGEND_GRAPH_LEFT,
        right=CDF_SIDE_LEGEND_GRAPH_RIGHT,
        top=0.94,
        bottom=0.16,
        hspace=0.32,
    )
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    handles = _plot_cdf_panel(axes[0], left_series, title=rf"$K={left_budget}$", xlim=xlim, show_ylabel=True)
    _plot_cdf_panel(axes[1], right_series, title=rf"$K={right_budget}$", xlim=xlim, show_ylabel=True)
    axes[0].set_xlabel("")
    axes[0].tick_params(labelbottom=False)
    return fig, axes, handles

def _compact_cdf_side_legend_label(label: str) -> str:
    labels = {
        "NARRAS (ETDI-RNT, cc=1)": "NARRAS\n    (ETDI-RNT, cc=1)",
        "ETDI-RNT (cc=0)": "ETDI-RNT\n    (cc=0)",
        "ETDI-Stateless (cc=1)": "ETDI-Stateless\n    (cc=1)",
        "ETDI-EMA (cc=1)": "ETDI-EMA\n    (cc=1)",
    }
    return labels.get(label, label)

def _cdf_rows(series_by_budget: dict[int, list[CdfSeries]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows = []
    sampled_rows = []
    for budget, series in sorted(series_by_budget.items()):
        for item in series:
            if item.errors.size == 0:
                continue
            summary_rows.append(
                {
                    "panel_budget": budget,
                    "method": item.method,
                    "label": item.label,
                    "source_kind": item.source_kind,
                    "source_budget": "" if item.source_budget is None else item.source_budget,
                    "sample_count": int(item.errors.size),
                    "mede": float(np.mean(item.errors)),
                    "r50": float(np.percentile(item.errors, 50.0)),
                    "r90": float(np.percentile(item.errors, 90.0)),
                    "r95": float(np.percentile(item.errors, 95.0)),
                    "r99": float(np.percentile(item.errors, 99.0)),
                    "max_distance": float(np.max(item.errors)),
                    "path": str(item.path),
                }
            )
            indices = np.unique(np.linspace(0, item.errors.size - 1, min(1200, item.errors.size), dtype=np.int64))
            cdf = (indices + 1).astype(np.float64) / float(item.errors.size)
            sampled_rows.extend(
                {
                    "panel_budget": budget,
                    "method": item.method,
                    "label": item.label,
                    "source_kind": item.source_kind,
                    "source_budget": "" if item.source_budget is None else item.source_budget,
                    "distance_rq_m": float(item.errors[index]),
                    "cdf": float(cdf_value),
                }
                for index, cdf_value in zip(indices, cdf, strict=True)
            )
    return summary_rows, sampled_rows

def _available_sparse_budgets(records: list[dict[str, Any]]) -> list[int]:
    return sorted({int(record["summary"]["budget"]) for record in records if not _is_dense_record(record)})

def _paper_budget_pairs(budgets: list[int]) -> list[tuple[int, int]]:
    budget_set = set(budgets)
    preferred = [pair for pair in PAIR_BUDGETS if pair[0] in budget_set and pair[1] in budget_set]
    if preferred:
        return preferred
    return [(budgets[0], budgets[1])] if len(budgets) >= 2 else []

def _plot_error_cdf(records: list[dict[str, Any]], output_dir: Path, dpi: int) -> None:
    budgets = _available_sparse_budgets(records)
    if not budgets:
        return
    series_by_budget = {budget: _cdf_series_for_budget(records, budget) for budget in budgets}
    series_by_budget = {budget: series for budget, series in series_by_budget.items() if series}
    if not series_by_budget:
        return

    for budget, series in series_by_budget.items():
        xlim = _cdf_xlim(series)
        fig, axis = plt.subplots(figsize=(3.5, 2.75))
        handles = _plot_cdf_panel(axis, series, title=rf"$K={budget}$", xlim=xlim, show_ylabel=True)
        axis.legend(
            handles=handles,
            loc="lower right",
            frameon=True,
            framealpha=0.92,
            borderpad=0.35,
            handlelength=1.7,
        )
        _save_figure(fig, output_dir / f"localization_error_cdf_k{budget}", dpi=dpi)

    for left_budget, right_budget in _paper_budget_pairs(list(series_by_budget)):
        left_series = series_by_budget[left_budget]
        right_series = series_by_budget[right_budget]
        xlim = _cdf_xlim(left_series + right_series)
        with plt.rc_context(CDF_SIDE_LEGEND_RC):
            fig, axes, handles = _plot_cdf_pair_vertical_side_legend(
                left_series,
                right_series,
                left_budget=left_budget,
                right_budget=right_budget,
                xlim=xlim,
            )
            legend_labels = [_compact_cdf_side_legend_label(handle.get_label()) for handle in handles]
            fig.legend(
                handles=handles,
                labels=legend_labels,
                loc="center right",
                bbox_to_anchor=(CDF_SIDE_LEGEND_ANCHOR_X, 0.52),
                ncol=1,
                frameon=True,
                framealpha=0.94,
                borderpad=0.36,
                handlelength=1.35,
                handletextpad=0.44,
                labelspacing=0.30,
            )
            _save_existing_figure(
                fig,
                output_dir / f"current_geometry_error_cdf_k{left_budget}_k{right_budget}_vertical_v3",
                dpi=dpi,
            )
            _save_existing_figure(fig, output_dir / f"current_geometry_error_cdf_k{left_budget}_k{right_budget}", dpi=dpi)
            _save_figure(fig, output_dir / f"localization_error_cdf_k{left_budget}_k{right_budget}", dpi=dpi)

    summary_rows, sampled_rows = _cdf_rows(series_by_budget)
    save_json(output_dir / "localization_error_cdf_summary.json", summary_rows)
    save_csv(output_dir / "localization_error_cdf_summary.csv", summary_rows)
    save_csv(output_dir / "localization_error_cdf_sampled.csv", sampled_rows)

def _grid_to_numpy(grid: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means = np.asarray(
        [[np.nan if value is None else float(value) for value in row] for row in grid.get("mean", [])],
        dtype=np.float64,
    )
    counts = np.asarray(grid.get("count", np.zeros_like(means, dtype=np.int64)), dtype=np.int64)
    x_edges = np.asarray(grid.get("x_edges", np.arange(means.shape[1] + 1)), dtype=np.float64)
    y_edges = np.asarray(grid.get("y_edges", np.arange(means.shape[0] + 1)), dtype=np.float64)
    return means, counts, x_edges, y_edges

def _grid_mean(
    positions: np.ndarray,
    values: np.ndarray,
    grid_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xy = np.asarray(positions[:, :2], dtype=np.float64)
    scalar = np.asarray(values, dtype=np.float64).reshape(-1)
    x_edges = np.linspace(float(xy[:, 0].min()), float(xy[:, 0].max()), grid_size + 1)
    y_edges = np.linspace(float(xy[:, 1].min()), float(xy[:, 1].max()), grid_size + 1)

    x_index = np.clip(np.searchsorted(x_edges, xy[:, 0], side="right") - 1, 0, grid_size - 1)
    y_index = np.clip(np.searchsorted(y_edges, xy[:, 1], side="right") - 1, 0, grid_size - 1)
    sums = np.zeros((grid_size, grid_size), dtype=np.float64)
    counts = np.zeros((grid_size, grid_size), dtype=np.int64)
    for col, row, value in zip(x_index, y_index, scalar, strict=True):
        sums[row, col] += value
        counts[row, col] += 1

    means = np.full_like(sums, np.nan, dtype=np.float64)
    mask = counts > 0
    means[mask] = sums[mask] / counts[mask]
    return means, counts, x_edges, y_edges

def _inner_empty_cell_mask(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    empty = ~finite
    outside = np.zeros(empty.shape, dtype=bool)
    stack: list[tuple[int, int]] = []
    rows, cols = empty.shape
    for col in range(cols):
        if empty[0, col]:
            stack.append((0, col))
        if empty[rows - 1, col]:
            stack.append((rows - 1, col))
    for row in range(rows):
        if empty[row, 0]:
            stack.append((row, 0))
        if empty[row, cols - 1]:
            stack.append((row, cols - 1))
    while stack:
        row, col = stack.pop()
        if row < 0 or row >= rows or col < 0 or col >= cols:
            continue
        if outside[row, col] or not empty[row, col]:
            continue
        outside[row, col] = True
        stack.extend([(row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)])
    return empty & ~outside

def _fill_inner_empty_cells_from_neighbors(values: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray]:
    filled = np.asarray(values, dtype=np.float64).copy()
    fill_candidates = _inner_empty_cell_mask(filled)
    fill_mask = np.zeros(filled.shape, dtype=bool)
    for _ in range(max(0, int(passes))):
        next_values = filled.copy()
        changed = 0
        for row, col in np.argwhere(fill_candidates & ~np.isfinite(filled)):
            row_start = max(0, row - 1)
            row_stop = min(filled.shape[0], row + 2)
            col_start = max(0, col - 1)
            col_stop = min(filled.shape[1], col + 2)
            neighbors = filled[row_start:row_stop, col_start:col_stop]
            finite = neighbors[np.isfinite(neighbors)]
            if finite.size < 2:
                continue
            next_values[row, col] = float(np.mean(finite))
            fill_mask[row, col] = True
            changed += 1
        filled = next_values
        if changed == 0:
            break
    return filled, fill_mask

def _spatial_grid_for_record(record: dict[str, Any], config: ExperimentConfig) -> SpatialMedeGrid | None:
    run_dir = Path(record["path"])
    bundle_path = run_dir / "test_bundle.npz"
    if bundle_path.exists():
        bundle = _load_bundle(bundle_path)
        positions = np.asarray(bundle["position"], dtype=np.float64)
        predictions = np.asarray(bundle["prediction"], dtype=np.float64)
        if positions.size and predictions.size and positions.shape == predictions.shape:
            distances = np.linalg.norm(predictions - positions, axis=-1)
            means, counts, x_edges, y_edges = _grid_mean(
                positions,
                distances,
                config.evaluation.spatial_grid_size,
            )
            filled, fill_mask = _fill_inner_empty_cells_from_neighbors(means, passes=SPATIAL_FILL_PASSES)
            return SpatialMedeGrid(
                budget=int(record["summary"]["budget"]),
                path=run_dir,
                positions=positions,
                mede_grid=means,
                filled_mede_grid=filled,
                fill_mask=fill_mask,
                count_grid=counts,
                x_edges=x_edges,
                y_edges=y_edges,
                sample_mede=float(np.mean(distances)),
                sample_r50=float(np.percentile(distances, 50.0)),
                sample_r90=float(np.percentile(distances, 90.0)),
            )

    metrics = record["test_metrics"]
    error_grid = metrics.get("spatial_error")
    if not error_grid:
        return None
    means, counts, x_edges, y_edges = _grid_to_numpy(error_grid)
    filled, fill_mask = _fill_inner_empty_cells_from_neighbors(means, passes=SPATIAL_FILL_PASSES)
    localization = metrics.get("localization", {})
    return SpatialMedeGrid(
        budget=int(record["summary"]["budget"]),
        path=run_dir,
        positions=np.empty((0, 2), dtype=np.float64),
        mede_grid=means,
        filled_mede_grid=filled,
        fill_mask=fill_mask,
        count_grid=counts,
        x_edges=x_edges,
        y_edges=y_edges,
        sample_mede=float(localization.get("mean_error", np.nan)),
        sample_r50=float(localization.get("median_error", np.nan)),
        sample_r90=float(localization.get("p90_error", np.nan)),
    )

def _representative_narras_record(records: list[dict[str, Any]], budget: int) -> dict[str, Any] | None:
    candidates = [
        record
        for record in records
        if _style_key_for_summary(record["summary"]) == "narras"
        and not _is_dense_record(record)
        and int(record["summary"]["budget"]) == budget
    ]
    if not candidates:
        candidates = [
            record
            for record in records
            if str(record["summary"].get("method")) == "etdi_rnt"
            and not _is_dense_record(record)
            and int(record["summary"]["budget"]) == budget
        ]
    if not candidates:
        return None
    return sorted(candidates, key=_record_sort_key)[0]

def _load_raa_geometry(spec_path: Path) -> list[dict[str, np.ndarray | str]]:
    if not spec_path.exists():
        return []
    spec = _load_json(spec_path)
    arrays = []
    for index, antenna in enumerate(spec.get("antennas", [])):
        if antenna.get("type") != "array":
            continue
        name = str(antenna.get("name", f"Antenna Array {index + 1}"))
        suffix = name.rsplit(" ", 1)[-1]
        location = np.asarray(antenna["location"][:2], dtype=np.float64)
        direction = np.asarray(antenna["direction"][:2], dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm > 0.0:
            direction = direction / norm
        arrays.append({"label": suffix, "location": location, "direction": direction})
    return arrays

def _masked_cmap(name: str) -> matplotlib.colors.Colormap:
    cmap = plt.get_cmap(name).copy()
    cmap.set_bad((1.0, 1.0, 1.0, 0.0))
    return cmap

def _spatial_mede_norm(grids: list[SpatialMedeGrid]) -> matplotlib.colors.Normalize:
    finite_chunks = [
        grid.filled_mede_grid[np.isfinite(grid.filled_mede_grid)]
        for grid in grids
        if np.any(np.isfinite(grid.filled_mede_grid))
    ]
    if not finite_chunks:
        return matplotlib.colors.Normalize(vmin=0.0, vmax=1.0)
    values = np.concatenate(finite_chunks)
    vmax = float(np.max(values))
    if not np.isfinite(vmax) or vmax <= 0.0:
        vmax = 1.0
    return matplotlib.colors.PowerNorm(gamma=0.58, vmin=0.0, vmax=vmax)

def _spatial_axis_limits(
    grid: SpatialMedeGrid,
    arrays: list[dict[str, np.ndarray | str]],
) -> tuple[tuple[float, float], tuple[float, float]]:
    antenna_xy = np.asarray([entry["location"] for entry in arrays], dtype=np.float64) if arrays else np.empty((0, 2))
    grid_corners = np.array(
        [
            [grid.x_edges[0], grid.y_edges[0]],
            [grid.x_edges[-1], grid.y_edges[-1]],
        ],
        dtype=np.float64,
    )
    point_xy = grid.positions[:, :2] if grid.positions.size else grid_corners
    all_xy = point_xy if antenna_xy.size == 0 else np.vstack([point_xy, antenna_xy])
    span = np.maximum(all_xy.max(axis=0) - all_xy.min(axis=0), 1.0)
    pad = 0.06 * span
    xlim = (float(all_xy[:, 0].min() - pad[0]), float(all_xy[:, 0].max() + pad[0]))
    ylim = (float(all_xy[:, 1].min() - pad[1]), float(all_xy[:, 1].max() + pad[1]))
    return xlim, ylim

def _plot_raa_overlay(axis: plt.Axes, arrays: list[dict[str, np.ndarray | str]]) -> None:
    label_offsets = {
        "A": (0.22, 0.18),
        "B": (0.22, 0.16),
        "C": (0.20, 0.12),
        "D": (0.20, 0.18),
    }
    for entry in arrays:
        xy = np.asarray(entry["location"], dtype=np.float64)
        label = str(entry["label"])
        axis.scatter(
            [xy[0]],
            [xy[1]],
            marker="^",
            s=46,
            facecolor="white",
            edgecolor="#111111",
            linewidth=1.15,
            zorder=7,
        )
        dx, dy = label_offsets.get(label, (0.2, 0.16))
        axis.text(
            xy[0] + dx,
            xy[1] + dy,
            label,
            fontsize=7.4,
            fontweight="bold",
            color="#111111",
            zorder=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 0.45},
        )

def _plot_spatial_mede_panel(
    axis: plt.Axes,
    grid: SpatialMedeGrid,
    arrays: list[dict[str, np.ndarray | str]],
    norm: matplotlib.colors.Normalize,
    show_ylabel: bool,
    aspect: str | float = "equal",
) -> matplotlib.collections.QuadMesh:
    values = np.ma.masked_invalid(grid.filled_mede_grid)
    mesh = axis.pcolormesh(
        grid.x_edges,
        grid.y_edges,
        values,
        shading="auto",
        cmap=_masked_cmap("turbo"),
        norm=norm,
        rasterized=True,
        zorder=1,
    )
    _plot_raa_overlay(axis, arrays)
    xlim, ylim = _spatial_axis_limits(grid, arrays)
    axis.set_xlim(*xlim)
    axis.set_ylim(*ylim)
    axis.set_aspect(aspect, adjustable="box")
    axis.set_title(rf"$K={grid.budget}$ (average MEDE={grid.sample_mede:.3f} m)")
    axis.set_xlabel(r"$x$ position (m)")
    if show_ylabel:
        axis.set_ylabel(r"$y$ position (m)")
    axis.grid(True, alpha=0.11, linewidth=0.45)
    return mesh

def _grid_rows(
    values: np.ndarray,
    filled_values: np.ndarray,
    fill_mask: np.ndarray,
    counts: np.ndarray,
    x_edges: np.ndarray,
    y_edges: np.ndarray,
    budget: int,
) -> list[dict[str, Any]]:
    rows = []
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            original_value = values[row, col]
            filled_value = filled_values[row, col]
            rows.append(
                {
                    "budget": budget,
                    "x_left": float(x_edges[col]),
                    "x_right": float(x_edges[col + 1]),
                    "y_left": float(y_edges[row]),
                    "y_right": float(y_edges[row + 1]),
                    "cell_mede": None if not np.isfinite(original_value) else float(original_value),
                    "display_cell_mede": None if not np.isfinite(filled_value) else float(filled_value),
                    "filled_from_neighbors": int(fill_mask[row, col]),
                    "count": int(counts[row, col]),
                }
            )
    return rows

def _spatial_grids(records: list[dict[str, Any]], config: ExperimentConfig) -> dict[int, SpatialMedeGrid]:
    grids = {}
    for budget in _available_sparse_budgets(records):
        record = _representative_narras_record(records, budget)
        if record is None:
            continue
        grid = _spatial_grid_for_record(record, config)
        if grid is not None:
            grids[budget] = grid
    return grids

def _plot_spatial_error_maps(records: list[dict[str, Any]], config: ExperimentConfig, output_dir: Path, dpi: int) -> None:
    grids = _spatial_grids(records, config)
    if not grids:
        return
    arrays = _load_raa_geometry(config.dataset.raw_dir / "spec.json")

    for budget, grid in sorted(grids.items()):
        norm = _spatial_mede_norm([grid])
        fig = plt.figure(figsize=(3.5, 2.95), constrained_layout=True)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.04)
        axis = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 1])
        mesh = _plot_spatial_mede_panel(axis, grid, arrays, norm=norm, show_ylabel=True)
        colorbar = fig.colorbar(mesh, cax=cax)
        colorbar.set_label("MEDE (m)")
        if arrays:
            axis.scatter([], [], marker="^", s=46, facecolor="white", edgecolor="#111111", label="RAAs")
            axis.legend(loc="upper left", frameon=True, framealpha=0.88, borderpad=0.3, handlelength=1.2)
        _save_existing_figure(fig, output_dir / f"narras_spatial_mede_map_k{budget}", dpi=dpi)
        _save_figure(fig, output_dir / f"spatial_error_distribution_k{budget}", dpi=dpi)

    for left_budget, right_budget in _paper_budget_pairs(sorted(grids)):
        left_grid = grids[left_budget]
        right_grid = grids[right_budget]
        norm = _spatial_mede_norm([left_grid, right_grid])
        fig = plt.figure(figsize=(3.5, 5.25), constrained_layout=True)
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.0, 0.045],
            height_ratios=[1.0, 1.0],
            wspace=0.04,
            hspace=0.015,
        )
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
        cax = fig.add_subplot(gs[:, 1])
        mesh = _plot_spatial_mede_panel(axes[0], left_grid, arrays, norm=norm, show_ylabel=True)
        _plot_spatial_mede_panel(axes[1], right_grid, arrays, norm=norm, show_ylabel=True)
        axes[0].set_xlabel("")
        axes[0].tick_params(labelbottom=False)
        colorbar = fig.colorbar(mesh, cax=cax)
        colorbar.set_label("MEDE (m)")
        _save_existing_figure(
            fig,
            output_dir / f"narras_spatial_mede_map_k{left_budget}_k{right_budget}_vertical",
            dpi=dpi,
        )
        _save_existing_figure(fig, output_dir / f"narras_spatial_mede_map_k{left_budget}_k{right_budget}", dpi=dpi)
        _save_figure(fig, output_dir / f"spatial_error_distribution_k{left_budget}_k{right_budget}", dpi=dpi)

    cell_rows = []
    summary_rows = []
    for budget, grid in sorted(grids.items()):
        cell_rows.extend(
            _grid_rows(
                grid.mede_grid,
                grid.filled_mede_grid,
                grid.fill_mask,
                grid.count_grid,
                grid.x_edges,
                grid.y_edges,
                budget=budget,
            )
        )
        summary_rows.append(
            {
                "budget": budget,
                "path": str(grid.path),
                "sample_mede": grid.sample_mede,
                "sample_r50": grid.sample_r50,
                "sample_r90": grid.sample_r90,
                "grid_size": int(grid.mede_grid.shape[0]),
                "filled_cells": int(np.sum(grid.fill_mask)),
                "observed_cells": int(np.sum(grid.count_grid > 0)),
                "display_finite_cells": int(np.sum(np.isfinite(grid.filled_mede_grid))),
            }
        )
    save_csv(output_dir / "spatial_error_distribution_cells.csv", cell_rows)
    save_json(
        output_dir / "spatial_error_distribution_summary.json",
        {
            "metric": "MEDE",
            "fill_rule": f"Only enclosed empty display cells are filled for visualization with up to {SPATIAL_FILL_PASSES} passes of immediate 8-neighbor averaging; boundary-connected empty cells remain blank.",
            "raa_geometry": [
                {
                    "label": str(entry["label"]),
                    "location": np.asarray(entry["location"], dtype=float).tolist(),
                    "direction": np.asarray(entry["direction"], dtype=float).tolist(),
                }
                for entry in arrays
            ],
            "budgets": summary_rows,
            "grids": {
                str(budget): {
                    "x_edges": grid.x_edges.tolist(),
                    "y_edges": grid.y_edges.tolist(),
                    "cell_mede": _jsonify_grid(grid.mede_grid),
                    "display_cell_mede": _jsonify_grid(grid.filled_mede_grid),
                    "filled_from_neighbors": grid.fill_mask.astype(int).tolist(),
                    "count": grid.count_grid.tolist(),
                }
                for budget, grid in sorted(grids.items())
            },
        },
    )

def build_artifacts(config: ExperimentConfig) -> None:
    """Build the tables and figures from completed experiment runs."""

    if config.artifacts is None:
        raise RuntimeError("Artifact paths must be defined in the config.")
    artifacts_dir = ensure_dir(config.artifacts.artifacts_dir)
    records = _collect_records(config.artifacts.runs_dir, config)
    if not records:
        raise RuntimeError(
            f"No experiment outputs were found in {config.artifacts.runs_dir}. "
            "Run 'bash run.sh run' successfully before building artifacts."
        )
    _configure_matplotlib()
    aggregated = _aggregate_records(records)
    save_json(artifacts_dir / "aggregated_metrics.json", list(aggregated.values()))
    _plot_error_cdf(records, artifacts_dir / "plots", config.artifacts.dpi)
    _plot_spatial_error_maps(records, config, artifacts_dir / "plots", config.artifacts.dpi)
    _write_results_table(aggregated, artifacts_dir / "tables")
    _write_geometry_table(aggregated, config, artifacts_dir / "tables")