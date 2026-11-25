#!/usr/bin/env bash
set -euo pipefail
cloud_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
competition_dir="$(dirname "$cloud_dir")"
repo="${1:-$(dirname "$competition_dir")/LaGoVAD-official-reproduction}"
repo="$(realpath -m -- "$repo")"
case "$repo/" in
    "$competition_dir/"*) echo "Choose a directory outside the competition checkout" >&2; exit 2 ;;
esac
[[ ! -e "$repo" ]] || { echo "Target already exists: $repo" >&2; exit 2; }
git clone -- https://github.com/Kamino666/LaGoVAD-PreVAD.git "$repo"
git -C "$repo" checkout --detach e2b93f859ff3077e8ce35e4ce7abae52dfe6a49b
printf '\n/ckpts/\n' >> "$repo/.git/info/exclude"
git -C "$repo" rev-parse HEAD
