#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
"$V" -Bu -m unittest discover -v -s tests >reports/cpu.log 2>&1
"$V" -Bu run.py plan formal_preview >reports/formal_resolved.json
"$V" -Bu support/evaluate_route_a1.py --phase a1 --preflight --obs 512 >reports/id_preflight.log 2>&1
