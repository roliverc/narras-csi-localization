"""CLI entry point for generating figures and tables from completed runs."""

import argparse

from etdi.artifacts import build_artifacts
from etdi.config import load_experiment_config

def main() -> None:
    """Parse CLI arguments and build experiment artifacts."""

    parser = argparse.ArgumentParser(description="Build ETDI figures and tables from run outputs.")
    parser.add_argument("--config", required=True, help="Path to the experiment TOML config.")
    args = parser.parse_args()

    config = load_experiment_config(args.config)

    build_artifacts(config)

if __name__ == "__main__":
    main()