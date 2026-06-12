# NARRAS: DICHASUS cf0x Experiments

This repository contains the PyTorch implementation used to train and evaluate the NARRAS/ETDI localization models on the `dichasus-cf0x` dataset split reported in the paper **NARRAS: Edge-Triggered Distributed Inference for CSI-Based Localization in Vehicular IoT Networks**. It includes the proposed recurrent novelty trigger, the ETDI ablations, and the baselines used in the main comparison.

The paper preprint is available on arXiv: <https://arxiv.org/abs/2606.11914>.

If you use this code or build on the paper, please cite:

```bibtex
@misc{oliver2026narrasedgetriggereddistributedinference,
      title={NARRAS: Edge-Triggered Distributed Inference for CSI-Based Localization in Vehicular IoT Networks}, 
      author={Rodrigo Oliver and Ricardo Vazquez Alvarez and Alejandro Lancho and Stefano Rini},
      year={2026},
      eprint={2606.11914},
      archivePrefix={arXiv},
      primaryClass={eess.SP},
      url={https://arxiv.org/abs/2606.11914}, 
}
```

The experiments are organized around `configs/experiment.toml`, with a companion `lambda_cc = 0` configuration for the localization-only RNT variant. The artifact builder produces the result tables and localization-error figures used in the paper.

## Dataset

The experiments use the DICHASUS `cf0x` channel-state-information dataset, specifically the distributed antenna setup in an industrial environment, Day 1. The dataset is hosted by the DICHASUS project and DaRUS, is identified by DOI `10.18419/darus-2854`, and is described at <https://dichasus.inue.uni-stuttgart.de/datasets/data/dichasus-cf0x/>.

The trajectory split used by the experiments is listed below. Raw DICHASUS files are not redistributed in this repository; the preparation workflow downloads the required files when `dataset.auto_download = true`, or uses an existing local copy under `data/raw/dichasus-cf0x/`.

When using this code with the DICHASUS `cf0x` data, cite the dataset DOI and the DICHASUS channel-sounder paper requested by the dataset maintainers:

```bibtex
@data{dataset-dichasus-cf0x,
  author    = {Euchner, Florian and Gauger, Marc},
  publisher = {DaRUS},
  title     = {{CSI Dataset dichasus-cf0x: Distributed Antenna Setup in Industrial Environment, Day 1}},
  doi       = {doi:10.18419/darus-2854},
  url       = {https://doi.org/doi:10.18419/darus-2854},
  year      = {2022}
}

@inproceedings{dichasus2021,
  author    = {Florian Euchner and Marc Gauger and Sebastian D\"orner and Stephan ten Brink},
  title     = {{A Distributed Massive MIMO Channel Sounder for "Big CSI Data"-driven Machine Learning}},
  booktitle = {WSA 2021; 25th International ITG Workshop on Smart Antennas},
  year      = {2021}
}
```

## Repository Layout

```text
configs/
  experiment.toml              # main configuration, lambda_cc = 1
  experiment_rnt_lambda0.toml  # ETDI-RNT configuration with lambda_cc = 0
src/etdi/
  cli/                         # prepare, run, and artifact entry points
  data/                        # DICHASUS download/preprocessing and dataset loaders
  models/                      # encoder, triggers, fusion, and PCA baseline
  config.py                    # experiment configuration loading
  experiments.py               # training, threshold calibration, evaluation
  artifacts.py                 # reported tables and figures
  metrics.py                   # localization and charting metrics
  overhead.py                  # parameter-count summaries
pyproject.toml                 # package metadata and dependencies
run.sh                         # repository-local workflow wrapper
```

## Experimental Protocol

The default configuration uses the following trajectory split:

| Role | Trajectory |
| --- | --- |
| labeled training | `cf02` |
| unlabeled training | `cf04`, `cf05` |
| validation / model selection | `cf07` |
| test | `cf03` |

The reported budgets are `K = 1, 2, 3, 4`, with threshold calibration performed at every sparse training epoch on the validation split. The default random seed is `7`.

## Methods

| Method key | Paper label | Configuration |
| --- | --- | --- |
| `dense_reference` | DRR | Dense all-report reference. |
| `uniform_random` | URR | Random reporting with probability `K / 4`. |
| `received_power` | RPT | Thresholded received-power baseline. |
| `latent_drift` | LDT | Thresholded drift in the dense latent space. |
| `linear_projection_drift` | LP+DT | PCA projection followed by latent-drift thresholding. |
| `localization_only` | LO | RNT with `lambda_cc = 0`; geometry uses the pooled representation. |
| `etdi_stateless` | ETDI-Stateless | ETDI with a stateless latent trigger. |
| `etdi_ema` | ETDI-EMA | ETDI with exponential-moving-average drift memory. |
| `etdi_rnt` | ETDI-RNT | ETDI with the recurrent novelty trigger. |

## Installation

Python 3.11 or newer is required. A CUDA-capable PyTorch installation is recommended for the full runs.

```bash
cd narras-csi-localization
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Raw TFRecord preprocessing requires TensorFlow. Install the optional compatibility dependencies only if the preprocessed NumPy artifacts are not already available:

```bash
python -m pip install -e ".[compat]"
```

The default configuration sets `training.device = "cuda"`. For CPU-only execution, edit `configs/experiment.toml` and, if used, `configs/experiment_rnt_lambda0.toml` accordingly.

## Data Preparation

The configuration expects the DICHASUS cf0x files under:

```text
data/raw/dichasus-cf0x/
```

With `dataset.auto_download = true`, the preparation step downloads missing files and writes preprocessed arrays to `outputs/preprocessed/dichasus-cf0x/`:

```bash
bash run.sh prepare
```

Equivalent installed entry point:

```bash
etdi-prepare --config configs/experiment.toml
```

## Running the Main Experiments

Run the complete main suite from `configs/experiment.toml`:

```bash
ETDI_RUN_LABEL=main bash run.sh run
```

This trains/evaluates the dense reference, the four budgeted baselines, and the ETDI variants for all configured budgets. Outputs are written under `outputs/runs/<execution-tag>/`.

For a parallel run over the method-budget jobs:

```bash
ETDI_RUN_LABEL=main ETDI_PARALLEL_RUNS=4 bash run.sh run
```

To run only the proposed model:

```bash
ETDI_RUN_LABEL=etdi-rnt ETDI_METHODS=etdi_rnt bash run.sh run
```

To run the ETDI ablations:

```bash
ETDI_RUN_LABEL=etdi-ablations ETDI_METHODS=etdi_stateless,etdi_ema,localization_only bash run.sh run
```

To run the baselines:

```bash
ETDI_RUN_LABEL=baselines ETDI_METHODS=uniform_random,received_power,latent_drift,linear_projection_drift,dense_reference bash run.sh run
```

To run selected budgets only, for example to obtain single-budget or coupled-budget plot variants:

```bash
ETDI_RUN_LABEL=k1 ETDI_BUDGETS=1 bash run.sh run
ETDI_RUN_LABEL=k12 ETDI_BUDGETS=1,2 bash run.sh run
```

## Lambda-0 RNT Configuration

The companion configuration reproduces the `lambda_cc = 0` RNT setting:

```bash
ETDI_CONFIG=configs/experiment_rnt_lambda0.toml \
ETDI_RUN_LABEL=rnt-lambda0 \
ETDI_METHODS=etdi_rnt \
bash run.sh run
```

## Generating Tables and Figures

After a run completes, build the reported artifacts for that execution tag:

```bash
ETDI_EXECUTION_TAG=<execution-tag> bash run.sh artifacts
```

If the run was started with `ETDI_RUN_LABEL=main`, the execution tag is printed at launch and the corresponding outputs are under `outputs/runs/<execution-tag>/`. Artifacts are written to:

```text
outputs/artifacts/<execution-tag>/
```

The artifact builder reads the configured run-output tree before rendering figures. Setting `ETDI_EXECUTION_TAG` narrows the inputs to one execution tag; leaving it unset scans `outputs/runs/`, which is the appropriate mode when the final paper figures combine outputs from separately launched configurations. Use a clean run-output tree containing the intended runs to avoid mixing unintended duplicate runs.

The artifact builder emits:

| Output | Contents |
| --- | --- |
| `aggregated_metrics.json` | machine-readable aggregate metrics |
| `tables/table_results.{json,csv,tex}` | budget, mean activity, activity standard deviation, MEDE, R50, R90 |
| `tables/table_geometry.{json,csv,tex}` | trustworthiness and continuity for charting-enabled runs |
| `plots/localization_error_cdf_k<K>.{png,svg}` | paper-style single-budget localization-error CDF with log-scaled threshold axis, fixed ticks, `R50`/`R90` reference lines, and method-specific colors, markers, and line widths |
| `plots/localization_error_cdf_k<K1>_k<K2>.{png,svg}` | paper-style paired-budget localization-error CDF in a stacked vertical layout for coupled-budget comparisons |
| `plots/localization_error_cdf_summary.{json,csv}` and `plots/localization_error_cdf_sampled.csv` | machine-readable CDF summaries and sampled CDF curves |
| `plots/spatial_error_distribution_k<K>.{png,svg}` | paper-style ETDI-RNT spatial MEDE map for one budget, with physical axes and RAA overlays when `spec.json` is available |
| `plots/spatial_error_distribution_k<K1>_k<K2>.{png,svg}` | paper-style paired-budget ETDI-RNT spatial MEDE maps in a stacked vertical layout |
| `plots/spatial_error_distribution_summary.json` and `plots/spatial_error_distribution_cells.csv` | machine-readable spatial-map summaries and cell values |

The full workflow can also be run in one command:

```bash
ETDI_RUN_LABEL=main bash run.sh all
```

## Resuming Runs

To resume a previous execution tag in place:

```bash
ETDI_RESUME_FROM=<execution-tag> bash run.sh run
```

To extend the configured epoch budget while resuming:

```bash
ETDI_RESUME_FROM=<execution-tag> ETDI_EXTRA_EPOCHS=20 bash run.sh run
```

## Output Structure

```text
outputs/
  preprocessed/dichasus-cf0x/
  runs/
    _cache/                         # shared dense/PCA warm starts
    <execution-tag>/<method>/seed=<seed>/budget=<budget>/
  artifacts/
    <execution-tag>/
  logs/
    <invocation-token>/             # worker logs for parallel runs
```

Each run directory contains the saved checkpoint(s), summary files, selection/test metrics, evaluation bundles, and training history.
