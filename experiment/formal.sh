#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
exec "$V" -Bu run.py formal "$@"
