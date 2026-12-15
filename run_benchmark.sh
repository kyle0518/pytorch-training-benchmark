#!/bin/sh
name=${1:-gpu_benchmark}
exec python "$(dirname "$0")/run_benchmark.py" --suite --device cuda --exp_name "$name" --jsonl "$name.jsonl"
