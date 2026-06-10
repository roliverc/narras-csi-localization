"""CLI entry point for ETDI training and evaluation experiments."""

import argparse
import os

from etdi.config import load_experiment_config
from etdi.experiments import run_experiments

def main() -> None:
    """Parse CLI arguments and run the requested experiment methods."""

    parser = argparse.ArgumentParser(description="Run ETDI experiments.")
    parser.add_argument("--config", required=True, help="Path to the experiment TOML config.")
    parser.add_argument(
        "--methods",
        default=None,
        help="Optional comma-separated subset of methods to run.",
    )
    parser.add_argument(
        "--budgets",
        default=None,
        help="Optional comma-separated subset of budgets to run for budgeted methods.",
    )
    parser.add_argument(
        "--run-specs",
        default=None,
        help="Optional comma-separated exact run specs, e.g. 'etdi_rnt@1,etdi_ema@2'.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Optional execution-tag folder name to resume in-place from an existing outputs/runs/<tag> tree.",
    )
    parser.add_argument(
        "--extra-epochs",
        type=int,
        default=None,
        help="Optional number of additional dense/sparse epochs to add on top of the current config when resuming.",
    )
    args = parser.parse_args()

    run_specs_value = args.run_specs or os.environ.get("ETDI_RUN_SPECS")
    methods_value = args.methods or os.environ.get("ETDI_METHODS")
    budgets_value = args.budgets or os.environ.get("ETDI_BUDGETS")
    resume_from = args.resume_from or os.environ.get("ETDI_RESUME_FROM")
    extra_epochs_value = args.extra_epochs
    if extra_epochs_value is None:
        raw_extra_epochs = os.environ.get("ETDI_EXTRA_EPOCHS")
        extra_epochs_value = int(raw_extra_epochs) if raw_extra_epochs else 0
    if extra_epochs_value < 0:
        raise SystemExit("--extra-epochs / ETDI_EXTRA_EPOCHS must be non-negative.")
    if resume_from and not os.environ.get("ETDI_EXECUTION_TAG"):
        os.environ["ETDI_EXECUTION_TAG"] = resume_from

    config = load_experiment_config(args.config)
    if resume_from and extra_epochs_value:
        config.training.dense_epochs += extra_epochs_value
        config.training.sparse_epochs += extra_epochs_value

    if run_specs_value and (methods_value or budgets_value):
        raise SystemExit("--run-specs cannot be combined with --methods/--budgets or ETDI_METHODS/ETDI_BUDGETS.")

    methods = None
    budgets = None
    run_specs = None
    if run_specs_value:
        run_specs = [item.strip() for item in run_specs_value.split(",") if item.strip()]
    if methods_value:
        methods = [item.strip() for item in methods_value.split(",") if item.strip()]
    if budgets_value:
        budgets = [int(item.strip()) for item in budgets_value.split(",") if item.strip()]

    run_experiments(
        config,
        methods_override=methods,
        budgets_override=budgets,
        run_specs_override=run_specs,
        resume_from=resume_from,
    )

if __name__ == "__main__":
    main()