#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ $# != 1 ]]; then
    echo 'Usage: bash cloud/install.sh /absolute/path/to/conda-env' >&2
    exit 2
fi
prefix=$1
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo "Use Linux x86-64" >&2; exit 2; }
[[ "$prefix" == /* ]] || { echo 'Use an absolute conda prefix' >&2; exit 2; }
if [[ ! -x "$prefix/bin/python" ]]; then
    conda env create --prefix "$prefix" --file cloud/environment.autodl.yaml
fi
"$prefix/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu124 \
    torch==2.6.0+cu124 torchvision==0.21.0+cu124
"$prefix/bin/python" -m pip install -r cloud/requirements.txt
"$prefix/bin/python" -m pip check
