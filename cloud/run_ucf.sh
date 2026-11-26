#!/usr/bin/env bash
set -euo pipefail
cloud_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# != 2 && ( $# != 3 || "$3" != "--reuse-features" ) ]]; then
    echo 'Usage: bash cloud/run_ucf.sh /absolute/data-root /absolute/new-run-dir [--reuse-features]' >&2
    exit 2
fi
data_root=$1
run_dir=$2
[[ "$data_root" == /* && "$run_dir" == /* ]] || { echo 'Use absolute paths' >&2; exit 2; }
mkdir -p "$(dirname "$run_dir")"
mkdir "$run_dir"

export CUDA_VISIBLE_DEVICES=0
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/root/autodl-tmp/cache/huggingface}"
export MPLBACKEND=Agg
export COLUMNS=120
export NO_COLOR=1

{
    git -C "$cloud_dir/.." log -1 --format='%H %s'
    nvidia-smi
    python -VV
    python -m pip freeze
    conda list --prefix "$(dirname "$(dirname "$(command -v python)")")"
    ffmpeg -version
    ffprobe -version
    df -h "$data_root" "$run_dir"
    sha256sum "$data_root/other_datasets/ucf_test_anno.json"
    sha256sum "$cloud_dir"/*.py "$cloud_dir"/*.sh "$cloud_dir"/requirements.txt \
        "$cloud_dir"/environment.autodl.yaml "$cloud_dir"/weights.sha256
    python "$cloud_dir/preflight.py"
} 2>&1 | tee "$run_dir/environment.log"

if [[ -e "$data_root/other_datasets/ucf_features" && $# == 2 ]]; then
    echo 'Use a new data root or --reuse-features with the same-run official feature cache.' >&2
    exit 1
fi
python "$cloud_dir/check_inputs.py" videos "$data_root" "$run_dir/test-videos.csv" 2>&1 | tee "$run_dir/video-check.log"
python "$cloud_dir/official_entry.py" extract "$data_root" 2>&1 | tee "$run_dir/extract.log"
python "$cloud_dir/check_inputs.py" features "$data_root" "$run_dir/test-features.csv" 2>&1 | tee "$run_dir/feature-check.log"
python "$cloud_dir/official_entry.py" evaluate "$data_root" --predictions "$run_dir/predictions.jsonl" 2>&1 | tee "$run_dir/eval.log"

python - "$run_dir" <<'PY'
from pathlib import Path
import re
import sys
from decimal import Decimal

run = Path(sys.argv[1])
log = (run / "eval.log").read_text(encoding="utf-8").replace("\r", "\n")
log = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", log)
metrics = dict(re.findall(r"(?m)^\s*(AUC|AP):\s*(\d+(?:\.\d+)?)\s*$", log))
if set(metrics) != {"AUC", "AP"} or any(not 0 <= Decimal(v) <= 1 for v in metrics.values()):
    raise SystemExit("Official AUC/AP output missing or out of range")
delta = Decimal(metrics["AUC"]) * 100 - Decimal("81.12")
(run / "metrics.txt").write_text(
    f"ROC-AUC: {metrics['AUC']}\nAP: {metrics['AP']}\n"
    f"Paper Table 2 ROC-AUC: 81.12%\nDifference (percentage points): {delta:+.2f}\n",
    encoding="utf-8",
)
PY
cat "$run_dir/metrics.txt"
