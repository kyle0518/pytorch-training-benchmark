"""Summarize matching benchmark trials from JSONL. No PyTorch required."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

# Never pool different workloads, even if the experiment name was reused.
SETTINGS = (
    "experiment", "device", "device_name", "model", "precision", "compile_model",
    "input_mode", "batch_size", "workers", "cpu_threads", "warmup_steps",
    "steps", "seed", "torch", "torchvision", "cuda_runtime", "matmul_tf32",
    "cudnn_tf32",
)
RATES = ("step_samples_per_second", "wall_samples_per_second")


def validate(row):
    if not isinstance(row, dict):
        raise ValueError("expected a result object")
    # Records produced before input selection always used the data loader.
    row.setdefault("input_mode", "loader")
    row.setdefault("cpu_threads", None)
    for key in (*SETTINGS, *RATES, "samples", "skipped_updates", "peak_allocated_bytes"):
        if key not in row:
            raise ValueError(f"missing {key}")
    for key in ("experiment", "device", "device_name", "model", "precision", "torch", "torchvision"):
        if not isinstance(row[key], str) or not row[key].isprintable():
            raise ValueError(f"invalid {key}")
    if row["input_mode"] not in ("loader", "resident"):
        raise ValueError("invalid input_mode")
    if row["cuda_runtime"] is not None and not (
            isinstance(row["cuda_runtime"], str) and row["cuda_runtime"].isprintable()):
        raise ValueError("invalid cuda_runtime")
    for key in ("compile_model", "matmul_tf32", "cudnn_tf32"):
        if type(row[key]) is not bool:
            raise ValueError(f"invalid {key}")
    for key in ("steps", "batch_size", "workers", "warmup_steps", "seed", "samples",
                "skipped_updates", "cpu_threads", "peak_allocated_bytes"):
        if key in ("cpu_threads", "peak_allocated_bytes") and row[key] is None:
            continue
        low = 1 if key in ("steps", "batch_size", "cpu_threads") else 0
        if type(row[key]) is not int or row[key] < low:
            raise ValueError(f"invalid {key}")
    if row["samples"] != row["steps"] * row["batch_size"] or row["skipped_updates"] > row["steps"]:
        raise ValueError("inconsistent batch, sample or skipped-update count")
    for key in RATES:
        rate = row[key]
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"invalid {key}")


def read_groups(paths):
    groups = {}
    for path in paths:
        with path.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw.decode("utf-8"))
                    validate(row)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"{path}:{line}: {exc}") from exc
                key = tuple(row[name] for name in SETTINGS)
                # Only the samples needed for aggregation survive parsing.
                group = groups.setdefault(key, {"step": [], "wall": [], "skipped": 0, "peak": None})
                group["step"].append(row[RATES[0]])
                group["wall"].append(row[RATES[1]])
                group["skipped"] += row["skipped_updates"]
                if row["peak_allocated_bytes"] is not None:
                    group["peak"] = max(group["peak"] or 0, row["peak_allocated_bytes"])
    if not groups:
        raise ValueError("no benchmark records found")
    return groups


def summaries(paths):
    rows = []
    for key, group in read_groups(paths).items():
        result = dict(zip(SETTINGS, key))
        result["runs"] = len(group["step"])
        for metric in ("step", "wall"):
            values = group[metric]
            result[f"{metric}_median"] = statistics.median(values)
            result[f"{metric}_min"] = min(values)
            result[f"{metric}_max"] = max(values)
        result["skipped_updates"] = group["skipped"]
        result["peak_allocated_bytes"] = group["peak"]
        rows.append(result)
    return rows


def compare(rows, baseline):
    # Device name and index may differ; all workload and runtime flags must match.
    def signature(row):
        return (row["device"].split(":")[0], *(row[key] for key in SETTINGS[3:]))

    references = {}
    for row in rows:
        if row["experiment"] == baseline:
            key = signature(row)
            if key in references:
                raise ValueError("ambiguous baseline; give each reference device its own experiment name")
            references[key] = row
    if not references:
        raise ValueError(f"no experiment named {baseline!r}")
    for row in rows:
        ref = references.get(signature(row))
        valid = ref and not ref["skipped_updates"] and not row["skipped_updates"]
        for metric in ("step", "wall"):
            key = f"{metric}_median"
            row[f"{metric}_speedup"] = row[key] / ref[key] if valid else None


def print_summary(row):
    mode = "compiled" if row["compile_model"] else "eager"
    print(f"{row['experiment']} | {row['device']} ({row['device_name']}) | "
          f"{row['model']} {row['precision']} {mode} | {row['input_mode']} | {row['runs']} run(s)")
    print("  " + " ".join(f"{name}={row[name]}" for name in SETTINGS[7:]))
    for name in ("step", "wall"):
        ratio = ""
        if f"{name}_speedup" in row:
            speedup = row[f"{name}_speedup"]
            ratio = f" | {speedup:.3f}x" if speedup is not None else " | n/a"
        print(f"  {name}: {row[name + '_median']:.2f} samples/s "
              f"[{row[name + '_min']:.2f}, {row[name + '_max']:.2f}]{ratio}")
    print(f"  skipped_updates={row['skipped_updates']} peak_allocated_bytes={row['peak_allocated_bytes']}")


def csv_value(value):
    # Spreadsheet programs can treat user-supplied experiment labels as formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path, help="one or more JSONL result files")
    parser.add_argument("--format", choices=("text", "csv"), default="text")
    parser.add_argument("--baseline", help="compare median throughput to this experiment name")
    args = parser.parse_args()
    try:
        rows = summaries(args.files)
        if args.baseline:
            compare(rows, args.baseline)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.format == "csv":
        output = csv.writer(sys.stdout, lineterminator="\n")
        output.writerow(rows[0])
        output.writerows([csv_value(value) for value in row.values()] for row in rows)
    else:
        for row in rows:
            print_summary(row)


if __name__ == "__main__":
    main()
