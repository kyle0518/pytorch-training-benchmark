# GPU Benchmark

Measure **training throughput** for ResNet-50, Swin V2 Tiny or ViT-B/16 on one GPU or a CPU. A run performs forward, cross-entropy loss, backward and AdamW updates on synthetic 3 × 224 × 224 images. No dataset, pretrained weights or network access are needed after installation.

The report separates time spent on training steps from end-to-end time that also includes fetching and transferring batches. This is a speed test, not a model accuracy benchmark.

## Quick start

Use an isolated Python 3.11 or 3.12 environment. Install a matching pair of [PyTorch and TorchVision builds](https://pytorch.org/get-started/previous-versions/) for your GPU driver or CPU, then install the remaining requirements. For example, on Linux x86-64 **without a GPU**:

```sh
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run_benchmark.py --task resnet --device cpu --batch-size 1 --workers 0 --warmup-steps 1 --steps 1 --exp_name smoke --jsonl smoke.jsonl
```

Look for `BENCHMARK RESULTS` in `smoke.log` and one new JSON object in `smoke.jsonl`. The smoke test should report `"model": "resnet50"`, `"steps": 1`, `"samples": 1`, and positive throughput. A single step checks the installation, not sustained speed.

## Run a benchmark

For a CUDA installation, try a controlled run before the full suite:

```sh
python run_benchmark.py --task resnet --device cuda:0 --precision fp16 --batch-size 16 --workers 2 --warmup-steps 10 --steps 100 --exp_name trial --jsonl trial.jsonl
```

| Option | Meaning |
| --- | --- |
| `--task` | `resnet` → `resnet50`, `swintransformer` → `swin_v2_t`, `vit` → `vit_b_16` |
| `--device` | `cpu`, `cuda` or `cuda:N`. If omitted, select CUDA when available, otherwise CPU. An explicit CUDA request never falls back to CPU. |
| `--precision` | `fp32` (default), `fp16` (CUDA only) or `bf16` (native support required on CUDA). Mixed precision uses autocast. |
| `--compile_model` | Enable `torch.compile`; requires a working compiler backend. |
| `--batch-size` | Exact batch size. Omit for a memory-based estimate adjusted for precision and compilation. If memory runs out, set a smaller value. |
| `--warmup-steps` / `--steps` | By default, run 5 unmeasured training batches (10 when compiled), then enough full batches for 10,000 images rounded down, at least one batch. |
| `--workers` / `--seed` | Loader processes (CPU: 0, CUDA: automatic; 0 disables multiprocessing) and PyTorch seed (default 0). A seed does not make hardware timings deterministic. |

For the CUDA matrix, run `sh run_benchmark.sh trial` on Linux or `run_benchmark.bat trial` in Windows Command Prompt. Both delegate to `python run_benchmark.py --suite --device cuda --exp_name trial --jsonl trial.jsonl`. Each combination runs in a fresh process. If worker IPC is unavailable or batches time out after 60 seconds, use `--workers 0` with the Python command. The suite skips known unsupported modes, records failures, and exits nonzero if any attempted run fails. To cap the matrix cost, add `--steps 10 --warmup-steps 2 --batch-size 4` to the Python suite command.

## Interpret the numbers

- `step_samples_per_second` divides all measured samples by the sum of training-step durations. CUDA uses synchronized events on the selected device; CPU uses a monotonic clock. Data loading and host-to-device copies are outside the step timer.
- `wall_samples_per_second` includes batch retrieval, transfer, training and synchronization over the measured loop, excluding model construction and warm-up. A large gap can indicate a slow input pipeline.
- `peak_allocated_bytes` is peak PyTorch tensor memory on the selected GPU during measurement, not total card usage. It is null on CPU. `skipped_updates` counts measured FP16 steps where the gradient scaler reduced its scale; samples still count toward throughput.
- Text logs and optional JSONL results **append**. Use an existing output directory and different paths for the two files. Each result includes device, versions, seed, batch size, model, precision, compile and TF32 flags. FP32 runs can use TF32 on supported GPUs.

For fair comparisons, fix batch size, precision, workers and compiler mode, repeat runs on an idle machine, and compare the same metric. Automatic batch sizes differ by configuration. Synthetic input does not reproduce your storage or augmentation pipeline.

## Verification and contributions

Run `python -m unittest -v` from the repository root. Tests include a real CPU training step and CLI output checks; mocked CUDA selection and suite tests do **not** validate GPU speed, compilation or driver compatibility. For timing changes, include the command, environment, before/after JSON records and a regression test. Remove any private paths from logs before sharing.

## Historical results

These are the original reported samples/second and plots, not a rerun with the current timing method. The historical table labels one column **ViT-S**; the current `vit` task constructs **ViT-B/16**. Do not treat those values as a like-for-like baseline. A check mark denotes compilation, and N/A means unreported or untested.

<details>
<summary>Original GPU comparison and plots</summary>

| GPU Model | VRAM | Precision | Compile | ResNet50 | ViT-S | Swin-v2-T |
|-----------|------|-----------|---------|----------|-------|-----------|
| **GTX 1080 Ti** | 11GB | | | | | |
| | | FP32 | ❌ | 186.04 | 45.50 | 93.97 |
| | | FP16 | ❌ | 228.17 | 56.68 | 99.42 |
| **RTX 2080 Ti** | 11GB | | | | | |
| | | FP32 | ❌ | 285.70 | 87.43 | 162.64 |
| | | FP32 | ✅ | 290.70 | 86.64 | 207.21 |
| | | FP16 | ❌ | 632.09 | 252.88 | 243.74 |
| | | FP16 | ✅ | 837.97 | 265.70 | 457.09 |
| **RTX 3060** | 12GB | | | | | |
| | | FP32 | ❌ | 203.36 | 66.61 | 116.11 |
| | | FP32 | ✅ | 222.87 | 68.99 | 153.19 |
| **RTX 3080** | 10GB | | | | | |
| | | FP32 | ❌ | 434.58 | 146.98 | 234.94 |
| | | FP32 | ✅ | 457.96 | 143.55 | 307.99 |
| **RTX 3090** | 24GB | | | | | |
| | | FP32 | ❌ | 523.52 | 183.32 | 293.48 |
| | | FP32 | ✅ | 566.04 | 198.18 | 398.31 |
| **RTX 3090 Ti** | 24GB | | | | | |
| | | FP32 | ❌ | 556.69 | 198.40 | 325.77 |
| | | FP32 | ✅ | 626.94 | 214.42 | 461.40 |
| | | FP16 | ❌ | 988.34 | 432.91 | 414.51 |
| | | FP16 | ✅ | 1,300.40 | 489.87 | 836.21 |
| | | BF16 | ❌ | 909.60 | 427.35 | 411.41 |
| | | BF16 | ✅ | 1,385.43 | 492.30 | 655.00 |
| **RTX 4090** | 24GB | | | | | |
| | | FP32 | ❌ | 753.89 | 344.80 | 447.76 |
| | | FP32 | ✅ | 814.28 | 383.50 | 653.72 |
| **RTX A6000** | 48GB | | | | | |
| | | FP32 | ❌ | 534.27 | 239.11 | 304.40 |
| | | FP32 | ✅ | 566.34 | 267.96 | 446.24 |
| **Tesla T4** | 16GB | | | | | |
| | | FP32 | ❌ | 98.94 | 29.07 | 62.33 |
| | | FP32 | ✅ | 108.49 | 30.14 | N/A |
| | | FP16 | ❌ | 215.27 | 118.35 | 112.28 |
| | | FP16 | ✅ | 358.73 | 136.05 | 214.48 |
| **Tesla V100** | 32GB | | | | | |
| | | FP32 | ❌ | 368.26 | 105.07 | 209.90 |
| | | FP32 | ✅ | 392.08 | 110.09 | 271.49 |
| | | FP16 | ❌ | 779.25 | 384.17 | 355.81 |
| | | FP16 | ✅ | 1066.69 | 439.50 | 709.32 |


![Historical ResNet throughput](figures/resnet.png)
![Historical Swin throughput](figures/swin.png)
![Historical ViT throughput](figures/vit.png)

</details>
