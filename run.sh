#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${ETDI_CONFIG:-$ROOT_DIR/configs/experiment.toml}"
INVOCATION_TOKEN=""

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

usage() {
  cat <<'EOF'
Usage:
  ./run.sh prepare
  ./run.sh run
  ./run.sh artifacts
  ./run.sh all

Optional:
  ETDI_CONFIG=/path/to/config.toml ./run.sh all
  ETDI_PARALLEL_RUNS=3 bash run.sh run
  ETDI_METHODS=etdi_rnt,etdi_ema bash run.sh run
  ETDI_METHODS=etdi_rnt,etdi_ema ETDI_PARALLEL_RUNS=4 bash run.sh run
  ETDI_BUDGETS=1,2 bash run.sh run
  ETDI_RUN_LABEL=my-exp ETDI_METHODS=etdi_rnt bash run.sh run
  ETDI_LOG_DIR=/tmp/etdi-logs bash run.sh run
  ETDI_EXECUTION_TAG=my-exp bash run.sh run
  ETDI_RESUME_FROM=20260410-my-exp-pid1234 ETDI_METHODS=etdi_rnt bash run.sh run
  ETDI_RESUME_FROM=20260410-my-exp-pid1234 ETDI_EXTRA_EPOCHS=20 ETDI_METHODS=etdi_rnt bash run.sh run
EOF
}

sanitize_label() {
  local value="${1:-run}"
  value="${value//[^A-Za-z0-9._-]/_}"
  value="${value##[_-]}"
  value="${value%%[_-]}"
  if [[ -z "$value" ]]; then
    value="run"
  fi
  printf '%s\n' "$value"
}

invocation_token() {
  if [[ -z "$INVOCATION_TOKEN" ]]; then
    local stamp
    stamp="$(date +%Y%m%d-%H%M%S)"
    local label
    label="$(sanitize_label "${ETDI_RUN_LABEL:-run}")"
    INVOCATION_TOKEN="${stamp}-${label}-pid$$"
  fi
  printf '%s\n' "$INVOCATION_TOKEN"
}

log_dir_for_invocation() {
  if [[ -n "${ETDI_LOG_DIR:-}" ]]; then
    printf '%s\n' "$ETDI_LOG_DIR"
    return
  fi

  printf '%s\n' "$ROOT_DIR/outputs/logs/$(invocation_token)"
}

ensure_execution_tag() {
  if [[ -n "${ETDI_RESUME_FROM:-}" ]]; then
    ETDI_EXECUTION_TAG="$(sanitize_label "$ETDI_RESUME_FROM")"
    export ETDI_EXECUTION_TAG
    printf '%s\n' "$ETDI_EXECUTION_TAG"
    return
  fi
  if [[ -n "${ETDI_EXECUTION_TAG:-}" ]]; then
    ETDI_EXECUTION_TAG="$(sanitize_label "$ETDI_EXECUTION_TAG")"
  else
    ETDI_EXECUTION_TAG="$(invocation_token)"
  fi
  export ETDI_EXECUTION_TAG
  printf '%s\n' "$ETDI_EXECUTION_TAG"
}

run_prepare() {
  python -m etdi.cli.prepare --config "$CONFIG_PATH"
}

run_experiments() {
  local execution_tag
  execution_tag="$(ensure_execution_tag)"

  if [[ "${ETDI_PARALLEL_RUNS:-1}" -le 1 ]]; then
    echo "Execution tag: $execution_tag"
    ETDI_EXECUTION_TAG="$execution_tag" python -m etdi.cli.run_experiments --config "$CONFIG_PATH"
    return
  fi

  mapfile -t JOBS < <(
    python - <<'PY' "$CONFIG_PATH" "${ETDI_METHODS:-}" "${ETDI_BUDGETS:-}" "${ETDI_RUN_SPECS:-}"
import sys
from etdi.config import KNOWN_METHODS, load_experiment_config
from etdi.experiments import BUDGETED_METHODS

config = load_experiment_config(sys.argv[1])
methods_value = sys.argv[2].strip()
budgets_value = sys.argv[3].strip()
run_specs_value = sys.argv[4].strip()

if run_specs_value:
    for spec in [item.strip() for item in run_specs_value.split(",") if item.strip()]:
        print(spec)
    raise SystemExit

methods = list(config.methods)
if methods_value:
    selected = [item.strip() for item in methods_value.split(",") if item.strip()]
    unknown = [method for method in selected if method not in KNOWN_METHODS]
    if unknown:
        raise SystemExit(f"Unknown methods requested: {unknown}")
    methods = selected

budgets = config.training.budgets
if budgets_value:
    selected_budgets = {int(item.strip()) for item in budgets_value.split(",") if item.strip()}
    budgets = [budget for budget in budgets if budget in selected_budgets]

for method in methods:
    if method in BUDGETED_METHODS:
        for budget in budgets:
            print(f"{method}@{budget}")
    else:
        print(method)
PY
  )

  if [[ "${#JOBS[@]}" -eq 0 ]]; then
    echo "No runnable jobs found in config."
    exit 1
  fi

  local parallel_runs="${ETDI_PARALLEL_RUNS:-1}"
  local logs_dir
  logs_dir="$(log_dir_for_invocation)"
  mkdir -p "$logs_dir"
  {
    echo "timestamp=$(date --iso-8601=seconds)"
    echo "pid=$$"
    echo "execution_tag=$execution_tag"
    echo "config=$CONFIG_PATH"
    echo "parallel_runs=$parallel_runs"
    echo "methods=${ETDI_METHODS:-}"
    echo "budgets=${ETDI_BUDGETS:-}"
    echo "run_specs=${ETDI_RUN_SPECS:-}"
    echo "resume_from=${ETDI_RESUME_FROM:-}"
    echo "extra_epochs=${ETDI_EXTRA_EPOCHS:-}"
  } >"$logs_dir/invocation.env"
  echo "Execution tag: $execution_tag"
  echo "Writing worker logs to: $logs_dir"
  local -a pids=()
  cleanup_parallel_workers() {
    local pid
    echo
    echo "Stopping parallel ETDI workers..."
    for pid in "${pids[@]:-}"; do
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid" 2>/dev/null || true
      fi
    done
    sleep 1
    for pid in "${pids[@]:-}"; do
      if kill -0 "$pid" 2>/dev/null; then
        kill -9 "$pid" 2>/dev/null || true
      fi
    done
    for pid in "${pids[@]:-}"; do
      wait "$pid" 2>/dev/null || true
    done
  }
  trap cleanup_parallel_workers INT TERM

  for ((worker=0; worker<parallel_runs; worker++)); do
    local -a assigned=()
    for ((idx=worker; idx<${#JOBS[@]}; idx+=parallel_runs)); do
      assigned+=("${JOBS[$idx]}")
    done
    if [[ "${#assigned[@]}" -eq 0 ]]; then
      continue
    fi
    local run_specs_csv
    run_specs_csv="$(IFS=,; echo "${assigned[*]}")"
    echo "Starting worker $worker with jobs: $run_specs_csv"
    ETDI_METHODS="" \
    ETDI_BUDGETS="" \
    ETDI_RUN_SPECS="$run_specs_csv" \
    ETDI_EXECUTION_TAG="$execution_tag" \
      python -m etdi.cli.run_experiments --config "$CONFIG_PATH" \
      >"$logs_dir/run_worker_${worker}.log" 2>&1 &
    pids+=($!)
  done

  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  trap - INT TERM
  if [[ "$failed" -ne 0 ]]; then
    echo "One or more parallel workers failed. Check $logs_dir/run_worker_*.log"
    exit 1
  fi
}

run_artifacts() {
  if [[ -n "${ETDI_RESUME_FROM:-}" && -z "${ETDI_EXECUTION_TAG:-}" ]]; then
    ETDI_EXECUTION_TAG="$(sanitize_label "$ETDI_RESUME_FROM")"
    export ETDI_EXECUTION_TAG
  fi
  if [[ -n "${ETDI_EXECUTION_TAG:-}" ]]; then
    echo "Execution tag: $(sanitize_label "$ETDI_EXECUTION_TAG")"
  fi
  python -m etdi.cli.build_artifacts --config "$CONFIG_PATH"
}

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

case "$1" in
  prepare)
    run_prepare
    ;;
  run)
    run_experiments
    ;;
  artifacts)
    run_artifacts
    ;;
  all)
    run_prepare
    run_experiments
    run_artifacts
    ;;
  *)
    usage
    exit 1
    ;;
esac
