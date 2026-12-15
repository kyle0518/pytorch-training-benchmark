"""Time full training steps on a selected device, using synthetic images."""

import argparse
import itertools
import json
import logging
import math
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torchvision

from utils import (
    MODELS,
    get_batch_size,
    get_criterion,
    get_data_loader,
    get_model,
    get_num_workers,
    get_optimizer,
)


def resolve_device(requested):
    if requested is None:
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return torch.device("cpu")
    if not re.fullmatch(r"cuda(?::[0-9]+)?", requested):
        raise ValueError("device must be cpu, cuda or cuda:N")
    if not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu for a CPU run")
    index = int(requested.split(":")[1]) if ":" in requested else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {index} is not visible")
    torch.cuda.set_device(index)  # CUDA events and compilation use the current device.
    return torch.device("cuda", index)


def unsupported(device, precision, compile_model):
    if device.type == "cpu":
        return "CPU runs support fp32 and bf16 only" if precision == "fp16" else None
    major, _ = torch.cuda.get_device_capability(device)
    if compile_model and major < 7:
        return "torch.compile requires a newer GPU"
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return "GPU does not support native bf16"
    return None


def summarize(durations, batch_size, wall_seconds):
    if (not durations or not math.isfinite(wall_seconds) or wall_seconds <= 0
            or any(not math.isfinite(d) or d <= 0 for d in durations)):
        raise ValueError("no positive timing samples; increase the workload")
    samples = len(durations) * batch_size
    return {
        "steps": len(durations),
        "samples": samples,
        "step_samples_per_second": samples / sum(durations),
        "wall_samples_per_second": samples / wall_seconds,
        "wall_seconds": wall_seconds,
        "mean_step_seconds": statistics.mean(durations),
        "median_step_seconds": statistics.median(durations),
        "stdev_step_seconds": statistics.pstdev(durations),
        "min_step_seconds": min(durations),
        "max_step_seconds": max(durations),
    }


def device_batches(loader, device, input_mode):
    """Move pairs lazily for pipeline runs, or preload one pair before timing."""
    pairs = ((x.to(device), y.to(device)) for x, y in loader)
    if input_mode == "resident":
        return itertools.repeat(next(pairs))
    return pairs


def benchmark(args, device):
    reason = unsupported(device, args.precision, args.compile_model)
    if reason:
        raise ValueError(reason)
    cuda = device.type == "cuda"
    device_name = torch.cuda.get_device_name(device) if cuda else platform.processor() or platform.machine()
    if cuda:
        torch.backends.cudnn.benchmark = True
        if torch.cuda.get_device_capability(device)[0] >= 8:
            torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    batch_size = args.batch_size
    if batch_size is None:
        batch_size = get_batch_size(args.task, device)
        if args.compile_model:
            batch_size = max(1, batch_size // 2)
        if args.precision != "fp32":
            batch_size *= 2
    steps = args.steps or max(1, 10000 // batch_size)
    warmup = args.warmup_steps
    if warmup is None:
        warmup = 10 if args.compile_model else 5
    workers = args.workers
    if workers is None:
        workers = 0 if args.input_mode == "resident" else get_num_workers(device)
    config = {
        "task": args.task, "model": MODELS[args.task], "device": str(device),
        "device_name": device_name, "precision": args.precision,
        "compile_model": args.compile_model, "batch_size": batch_size,
        "workers": workers, "warmup_steps": warmup, "seed": args.seed,
        "input_mode": args.input_mode, "cpu_threads": torch.get_num_threads(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda if cuda else None,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32 if cuda else False,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32 if cuda else False,
    }
    logging.info("Starting %d measured training steps: %s", steps, json.dumps(config))
    loader = get_data_loader(
        batch_size, device=device, workers=workers,
        batches=1 if args.input_mode == "resident" else warmup + steps,
    )
    model = get_model(args.task, args.compile_model, device=device)
    model.train()
    optimizer = get_optimizer(model)
    criterion = get_criterion()
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    scaler = torch.amp.GradScaler("cuda") if cuda and args.precision == "fp16" else None
    if cuda:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

    def train_step(inputs, targets):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=dtype, enabled=args.precision != "fp32"):
            loss = criterion(model(inputs), targets)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        return loss.detach()

    # Warm the same forward, backward, optimizer and autocast paths that we time.
    batches = device_batches(loader, device, args.input_mode)
    for _ in range(warmup):
        train_step(*next(batches))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    durations = []
    skipped_updates = 0
    last_scale = scaler.get_scale() if scaler else None
    wall_start = time.perf_counter()
    for _ in range(steps):
        inputs, targets = next(batches)
        if cuda:
            start_event.record()
        else:
            start_time = time.perf_counter()

        loss = train_step(inputs, targets)
        if cuda:
            end_event.record()
            end_event.synchronize()
            elapsed = start_event.elapsed_time(end_event) / 1000
        else:
            elapsed = time.perf_counter() - start_time
        durations.append(elapsed)
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise ValueError("non-finite loss during measurement")
        if scaler:
            scale = scaler.get_scale()
            skipped_updates += int(scale < last_scale)
            last_scale = scale
    wall_seconds = time.perf_counter() - wall_start
    return {
        **config, **summarize(durations, batch_size, wall_seconds),
        "final_loss": loss_value, "skipped_updates": skipped_updates,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
    }


def launch_trials(args, device, task, precision, compiled):
    """Never forward --repeat: each child must execute exactly one trial."""
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--task", task,
        "--device", str(device), "--precision", precision, "--input-mode", args.input_mode,
        "--exp_name", args.exp_name, "--seed", str(args.seed),
    ]
    for flag in ("steps", "warmup_steps", "batch_size", "workers", "jsonl"):
        value = getattr(args, flag)
        if value is not None:
            cmd.extend(["--" + flag.replace("_", "-"), str(value)])
    if compiled:
        cmd.append("--compile_model")

    failures = 0
    for trial in range(1, args.repeat + 1):
        logging.info("Trial %d/%d: %s %s compile=%s", trial, args.repeat, task, precision, compiled)
        if subprocess.run(cmd).returncode:
            failures += 1
            logging.error("Trial %d failed: %s %s compile=%s", trial, task, precision, compiled)
    return failures


def run_suite(args, device):
    """Isolate GPU allocations and model state between configurations."""
    if device.type != "cuda":
        raise ValueError("the suite needs CUDA; use --task for a CPU benchmark")
    failures = 0
    for precision in ("fp32", "fp16", "bf16"):
        for compiled in (True, False):
            reason = unsupported(device, precision, compiled)
            if reason:
                logging.warning("Skipping %s compile=%s: %s", precision, compiled, reason)
                continue
            for task in MODELS:
                failures += launch_trials(args, device, task, precision, compiled)
    return int(failures > 0)


def append_result(path, result):
    """Keep the previous and new record separate even after a missing final LF."""
    line = json.dumps(result, allow_nan=False).encode("utf-8") + b"\n"
    with path.open("a+b") as output:
        if output.tell():
            output.seek(-1, 2)
            if output.read(1) != b"\n":
                line = b"\n" + line
        output.write(line)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--task", choices=tuple(MODELS))
    selection.add_argument("--suite", action="store_true", help="run all supported CUDA combinations")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--device", help="cpu, cuda or cuda:N (auto-select if omitted)")
    parser.add_argument("--compile_model", "--compile-model", action="store_true")
    parser.add_argument("--exp_name", "--exp-name", default="gpu_benchmark", help="log file stem")
    parser.add_argument("--jsonl", type=Path, help="append a JSON result per successful run")
    parser.add_argument("--steps", type=int, help="measured batches (default: 10,000 images rounded down)")
    parser.add_argument("--batch-size", type=int, help="override automatic batch sizing")
    parser.add_argument("--workers", type=int, help="data loader processes; 0 for synchronous loading")
    parser.add_argument("--warmup-steps", type=int, help="unmeasured training steps (default: 5, compiled: 10)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-mode", choices=("loader", "resident"), default="loader",
                        help="process fresh batches or reuse one device-resident batch")
    parser.add_argument("--repeat", type=int, default=1,
                        help="run each selected configuration in N separate processes")
    args = parser.parse_args(argv)
    for key, minimum in (("steps", 1), ("batch_size", 1), ("workers", 0), ("warmup_steps", 0), ("seed", 0)):
        value = getattr(args, key)
        if value is not None and value < minimum:
            parser.error(f"--{key.replace('_', '-')} must be at least {minimum}")
    if not args.exp_name.strip() or not args.exp_name.isprintable():
        parser.error("--exp-name must be a printable label or file stem")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.input_mode == "resident" and args.workers not in (None, 0):
        parser.error("resident input bypasses workers; omit --workers or use --workers 0")
    if args.seed > 2**64 - 1:
        parser.error("--seed must fit in 64 bits")
    if args.suite and (args.precision or args.compile_model):
        parser.error("--suite already includes all precisions and compile modes")
    if args.jsonl:
        log = Path(args.exp_name + ".log")
        if (args.jsonl.resolve() == log.resolve()
                or (args.jsonl.exists() and log.exists() and args.jsonl.samefile(log))):
            parser.error("--jsonl must differ from the text log")
        if not args.jsonl.parent.is_dir() or (args.jsonl.exists() and not args.jsonl.is_file()):
            parser.error("--jsonl must name a file in an existing directory")
    args.precision = args.precision or "fp32"
    return args


def main():
    args = parse_args()
    try:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(args.exp_name + ".log", encoding="utf-8"), logging.StreamHandler()],
        )
        device = resolve_device(args.device)
        if args.suite:
            return run_suite(args, device)
        if args.repeat > 1:
            reason = unsupported(device, args.precision, args.compile_model)
            if reason:
                raise ValueError(reason)
            failed = launch_trials(args, device, args.task, args.precision, args.compile_model)
            return int(failed > 0)
        result = benchmark(args, device)
        result["experiment"] = args.exp_name
        logging.info("BENCHMARK RESULTS: %s", json.dumps(result, allow_nan=False))
        logging.info("Training step: %.2f samples/second; end to end: %.2f samples/second",
                     result["step_samples_per_second"], result["wall_samples_per_second"])
        if result["skipped_updates"]:
            logging.warning("FP16 overflow skipped %d optimizer updates", result["skipped_updates"])
        if args.jsonl:
            append_result(args.jsonl, result)
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
