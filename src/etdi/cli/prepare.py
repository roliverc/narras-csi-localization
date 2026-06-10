"""CLI entry point for preprocessing the DICHASUS dataset."""

import argparse

from etdi.config import load_experiment_config
from etdi.data.prepare import prepare_dataset

def main() -> None:
    """Parse CLI arguments and prepare the processed dataset."""

    parser = argparse.ArgumentParser(description="Prepare DICHASUS cf0x data for ETDI.")
    parser.add_argument("--config", required=True, help="Path to the experiment TOML config.")
    args = parser.parse_args()

    config = load_experiment_config(args.config)

    prepare_dataset(config.dataset)

if __name__ == "__main__":
    main()
