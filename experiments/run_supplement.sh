#!/usr/bin/env bash
# Run from any directory. Set PANELS and OUT to the existing server artifacts.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

CORE_PY=${CORE_PY:-python}
TIREX_PY=${TIREX_PY:-$CORE_PY}
PANELS=${PANELS:-$PWD/data/clean}
OUT=${OUT:-$PWD/data/source_runs}
SUP=${SUP:-$OUT/ahss_supplement}
LOGS=$SUP/logs
export PYTHONDONTWRITEBYTECODE=1

if [ "$#" -eq 0 ]; then
  printf 'Usage: bash experiment/run_supplement.sh {shared|shared-report|rare|lightgbm|tirex2|patchtst|sparsetsf|cross-report} [dataset ...]\n' >&2
  exit 2
fi

mode=$1
shift
if [ "$#" -eq 0 ]; then
  case "$mode" in
    rare) set -- favorita rohlik ;;
    *) set -- favorita m5 rossmann rohlik ;;
  esac
fi
seen=' '
for dataset in "$@"; do
  case "$dataset" in
    favorita|m5|rossmann|rohlik) ;;
    *) printf 'Unknown dataset: %s\n' "$dataset" >&2; exit 2 ;;
  esac
  case "$seen" in
    *" $dataset "*) printf 'Duplicate dataset: %s\n' "$dataset" >&2; exit 2 ;;
  esac
  seen="$seen$dataset "
done
mkdir -p "$LOGS"

if [ "$mode" = shared ]; then
    pids=()
    for dataset in "$@"; do
      "$CORE_PY" -u experiments/run.py "$dataset" --panels "$PANELS" --output "$OUT" \
        --reuse-candidates --skip-evaluate --methods fixed_own_shared_gate fixed_other_shared_gate \
        > "$LOGS/shared_$dataset.log" 2>&1 &
      pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do
      wait "$pid" || status=1
    done
    [ "$status" -eq 0 ] || exit "$status"
    mode=shared-report
fi

run_ahss() {
  local dataset=$1 forecast_root=$2 run_root=$3
  "$CORE_PY" -u experiments/run.py "$dataset" --backbone "$mode" --panels "$PANELS" \
    --backbone-forecasts "$forecast_root" --shared-candidate-runs "$OUT/chronos" \
    --output "$run_root" --skip-evaluate --methods dynamic backbone
}

case "$mode" in
  shared-report)
    "$CORE_PY" -u experiments/supplement_report.py shared --panels "$PANELS" --runs "$OUT/chronos" \
      --datasets "$@" --output "$SUP/共享门控消融.md"
    ;;
  rare)
    audit=()
    if [ -n "${WEEKLY_AUDIT:-}" ]; then
      audit=(--weekly-audit "$WEEKLY_AUDIT")
    fi
    "$CORE_PY" -u experiments/supplement_report.py rare --panels "$PANELS" --runs "$OUT/chronos" \
      --datasets "$@" --output "$SUP/目标组配对结果.md" ${audit[@]+"${audit[@]}"}
    ;;
  lightgbm|tirex2)
    python=$CORE_PY
    options=(--workers "${TREE_WORKERS:-8}" --max-fit-queries-per-week "${TREE_MAX_QUERIES:-4096}")
    if [ "$mode" = tirex2 ]; then
      python=$TIREX_PY
      options=(--device "${TIREX_DEVICE:-cuda:0}" --batch "${TIREX_BATCH:-128}" \
               --tirex-model "${TIREX_MODEL:-NX-AI/TiRex-2}")
      if [ -n "${TIREX_TEST_RUNS:-}" ]; then
        options+=(--tirex-test-runs "$TIREX_TEST_RUNS")
      fi
    fi
    for dataset in "$@"; do
      "$python" -u experiments/supplement_backbones.py "$dataset" --backbone "$mode" \
        --panels "$PANELS" --output "$SUP/forecasts" "${options[@]}"
      run_ahss "$dataset" "$SUP/forecasts" "$SUP/runs"
    done
    ;;
  patchtst|sparsetsf)
    : "${PATCH_SPARSE_RUNS:?Set PATCH_SPARSE_RUNS to the root with DATASET/models/ predictions}"
    for dataset in "$@"; do
      for seed in 20261005 20261006 20261007; do
        forecast_root="$SUP/seed_forecasts/$seed"
        printf '%s %s seed %s\n' "$dataset" "$mode" "$seed"
        "$CORE_PY" -u experiments/supplement_backbones.py "$dataset" --backbone "$mode" \
          --panels "$PANELS" --patch-sparse-runs "$PATCH_SPARSE_RUNS" --source-seed "$seed" \
          --output "$forecast_root"
        run_ahss "$dataset" "$forecast_root" "$SUP/seed_runs/$seed"
      done
    done
    ;;
  cross-report)
    "$CORE_PY" -u experiments/supplement_report.py cross --panels "$PANELS" --runs "$OUT/chronos" \
      --cross-runs "$SUP/runs" --seed-runs "$SUP/seed_runs" \
      --datasets "$@" --output "$SUP/跨骨干验证.md"
    ;;
  *) printf 'Unknown task: %s\n' "$mode" >&2; exit 2 ;;
esac
