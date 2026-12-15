#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
if test "${TIPS_EVAL_APPROVAL:-}" != approved-480; then
    echo 'LOCKED. Separate evaluation approval is required.' >&2
    exit 2
fi
: "${1:?new training run id required}"
: "${2:?evaluation tag required}"
[[ "$1" =~ ^[A-Za-z0-9_-]+$ ]] && [[ "$2" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
export CUDA_VISIBLE_DEVICES="${TIPS_EVAL_GPU:-7}"
exec "$V" -Bu support/evaluate_route_a1.py --phase a1 --step 1005 --budget 2 --obs 512 --tag "$2" --checkpoint "$ROOT/runs/$1/exports/1005"
