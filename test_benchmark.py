import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_benchmark as bench
from utils import get_batch_size, get_data_loader


class BenchmarkTests(unittest.TestCase):
    def test_throughput_counts_all_batches_including_the_first(self):
        samples = bench.summarize([0.1, 0.3], 4, 0.5)
        self.assertEqual(samples["steps"], 2)
        self.assertEqual(samples["step_samples_per_second"], 20)
        self.assertEqual(samples["wall_samples_per_second"], 16)
        self.assertEqual(bench.summarize([1], 3, 2)["stdev_step_seconds"], 0)

    def test_bad_arguments_are_rejected_before_training(self):
        for arguments in [
            ["--steps", "0"], ["--batch-size", "0"], ["--workers", "-1"],
            ["--warmup-steps", "-1"], ["--jsonl", "gpu_benchmark.log"],
            ["--repeat", "0"], ["--input-mode", "resident", "--workers", "1"],
            ["--jsonl", "."], ["--exp-name", ""],
        ]:
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                with contextlib.redirect_stderr(io.StringIO()):
                    bench.parse_args(["--task", "resnet", *arguments])
        with self.assertRaisesRegex(ValueError, "device must"):
            bench.resolve_device("cuda:not-an-index")

    def test_cuda_request_never_falls_back_to_cpu(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA requested but unavailable"):
                bench.resolve_device("cuda")
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "device_count", return_value=2), \
                patch.object(torch.cuda, "set_device") as select:
            self.assertEqual(str(bench.resolve_device("cuda:1")), "cuda:1")
            select.assert_called_once_with(1)
            with self.assertRaisesRegex(ValueError, "not visible"):
                bench.resolve_device("cuda:2")

    def test_cpu_on_gpu_host_uses_synchronous_unpinned_loader(self):
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "get_device_properties", side_effect=AssertionError):
            device = bench.resolve_device("cpu")
            self.assertEqual(get_batch_size("resnet", device), 8)
            loader = get_data_loader(1, device=device, workers=0, batches=2)
            self.assertFalse(loader.pin_memory)
            self.assertIsNone(loader.prefetch_factor)
            self.assertEqual(loader.timeout, 0)
            self.assertEqual(bench.get_num_workers(device), 0)
            self.assertEqual(get_data_loader(1, device=device, workers=1).timeout, 60)
            self.assertEqual(len(loader), 2)
            self.assertIsNotNone(bench.unsupported(device, "fp16", False))

    def test_suite_uses_isolated_processes_and_propagates_errors(self):
        args = bench.parse_args(["--suite", "--steps", "1", "--workers", "0", "--jsonl", "a b.jsonl"])
        with patch.object(bench, "unsupported", return_value=None), \
                patch.object(subprocess, "run") as run, patch.object(bench.logging, "error"):
            run.return_value.returncode = 1
            self.assertEqual(bench.run_suite(args, torch.device("cuda:1")), 1)
            self.assertEqual(run.call_count, 18)
            for call in run.call_args_list:
                cmd = call.args[0]
                self.assertIn("cuda:1", cmd)
                self.assertIn("a b.jsonl", cmd)
                self.assertEqual(cmd[cmd.index("--workers") + 1], "0")

    def test_resident_reuses_one_tensor_pair_while_loader_advances(self):
        pairs = [(torch.tensor([i]), torch.tensor([i])) for i in range(2)]
        loader = bench.device_batches(pairs, torch.device("cpu"), "loader")
        self.assertEqual([int(x.item()) for x, _ in loader], [0, 1])
        resident = bench.device_batches(pairs, torch.device("cpu"), "resident")
        first = next(resident)
        for _ in range(4):
            self.assertIs(next(resident), first)
        for bad in [float("nan"), float("inf"), 0.0]:
            with self.assertRaises(ValueError):
                bench.summarize([1, bad], 1, 2)

    def test_repeats_never_spawn_recursively_and_complete_after_a_failure(self):
        args = bench.parse_args(["--task", "vit", "--repeat", "3", "--input-mode", "resident"])
        with patch.object(subprocess, "run") as run, patch.object(bench.logging, "error"):
            run.side_effect = [subprocess.CompletedProcess([], code) for code in (0, 1, 0)]
            failures = bench.launch_trials(args, torch.device("cpu"), "vit", "fp32", False)
            self.assertEqual(failures, 1)
            self.assertEqual(run.call_count, 3)
            for call in run.call_args_list:
                cmd = call.args[0]
                self.assertNotIn("--repeat", cmd)
                self.assertIn("resident", cmd)

    def test_repeated_cpu_training_feeds_a_standalone_report(self):
        with tempfile.TemporaryDirectory() as work:
            script = Path(bench.__file__).resolve()
            command = [
                sys.executable, str(script), "--task", "resnet", "--device", "cpu",
                "--batch-size", "1", "--steps", "1", "--warmup-steps", "0",
                "--repeat", "2", "--input-mode", "resident", "--jsonl", "test.jsonl",
            ]
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            subprocess.run(command, cwd=work, env=env, check=True, timeout=240)
            results = [json.loads(line) for line in (Path(work) / "test.jsonl").read_text().splitlines()]
            self.assertEqual(len(results), 2)
            for row in results:
                self.assertEqual(row["input_mode"], "resident")
                self.assertEqual(row["workers"], 0)
                self.assertGreater(row["cpu_threads"], 0)
                self.assertTrue(math.isfinite(row["final_loss"]))
            output = subprocess.check_output(
                [sys.executable, "-S", str(script.with_name("report_benchmark.py")), "test.jsonl"],
                cwd=work, text=True, timeout=30,
            )
            self.assertIn("resident | 2 run(s)", output)

    def test_real_cpu_training_and_jsonl(self):
        with tempfile.TemporaryDirectory() as work:
            command = [
                sys.executable, str(Path(bench.__file__).resolve()), "--task", "resnet",
                "--device", "cpu", "--workers", "0", "--batch-size", "1", "--steps", "1",
                "--warmup-steps", "1", "--exp_name", "test run", "--jsonl", "results.jsonl",
            ]
            path = Path(work) / "results.jsonl"
            path.write_text('{"previous":true}')
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            subprocess.run(command, cwd=work, env=env, check=True, timeout=180)
            history, result = map(json.loads, path.read_text().splitlines())
            self.assertEqual(history, {"previous": True})
            self.assertEqual(result["device"], "cpu")
            self.assertEqual(result["samples"], 1)
            self.assertEqual(result["steps"], 1)
            self.assertEqual(result["warmup_steps"], 1)
            self.assertEqual(result["model"], "resnet50")
            self.assertTrue(math.isfinite(result["final_loss"]))
            self.assertGreater(result["step_samples_per_second"], 0)
            self.assertGreater(result["wall_samples_per_second"], 0)
            self.assertIn("BENCHMARK RESULTS", (Path(work) / "test run.log").read_text())


if __name__ == "__main__":
    unittest.main()
