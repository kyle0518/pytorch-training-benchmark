"""The reporting tool and this suite use only the Python standard library."""

import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import report_benchmark as report


def sample(**changes):
    return {
        "experiment": "reference", "device": "cuda:0", "device_name": "card A",
        "precision": "fp32", "compile_model": False, "model": "resnet50",
        "workers": 0, "batch_size": 2, "warmup_steps": 1, "steps": 10,
        "samples": 20, "seed": 0, "torch": "2.5", "torchvision": "0.20",
        "cuda_runtime": "12.1", "matmul_tf32": True, "cudnn_tf32": True,
        "step_samples_per_second": 20.0, "wall_samples_per_second": 10.0,
        "skipped_updates": 0, "peak_allocated_bytes": 100, **changes,
    }


class ReportTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "results with spaces.jsonl"

    def write(self, *rows):
        self.path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    def test_medians_ranges_and_only_like_for_like_speedups(self):
        self.write(
            sample(), sample(step_samples_per_second=10, wall_samples_per_second=5),
            sample(step_samples_per_second=90, wall_samples_per_second=40, peak_allocated_bytes=150),
            sample(experiment="next", device_name="card B", step_samples_per_second=30),
            sample(experiment="next", device_name="card B", workers=1),
            sample(experiment="next", device_name="card B", input_mode="resident"),
            sample(experiment="other", skipped_updates=1),
        )
        rows = report.summaries([self.path])
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[0]["runs"], 3)
        self.assertEqual(rows[0]["step_median"], 20)
        self.assertEqual(rows[0]["wall_min"], 5)
        self.assertEqual(rows[0]["wall_max"], 40)
        self.assertEqual(rows[0]["peak_allocated_bytes"], 150)
        self.assertEqual(rows[0]["input_mode"], "loader")  # older record
        report.compare(rows, "reference")
        self.assertEqual(rows[1]["step_speedup"], 1.5)
        self.assertEqual(rows[1]["wall_speedup"], 1)
        for row in rows[2:]:
            self.assertIsNone(row["step_speedup"])

    def test_missing_and_ambiguous_reference_are_errors(self):
        self.write(sample(), sample(device_name="card B"))
        rows = report.summaries([self.path])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            report.compare(rows, "reference")
        with self.assertRaisesRegex(ValueError, "no experiment"):
            report.compare(rows, "absent")

    def test_csv_round_trip_and_unsafe_spreadsheet_label(self):
        self.write(sample(experiment="=1+1", device_name="GPU, test"))
        output = subprocess.check_output(
            [sys.executable, "-S", report.__file__, "--format", "csv", str(self.path)],
            text=True, timeout=30)
        rows = list(csv.DictReader(io.StringIO(output)))
        self.assertEqual(rows[0]["experiment"], "'=1+1")
        self.assertEqual(rows[0]["device_name"], "GPU, test")
        self.assertEqual(rows[0]["runs"], "1")

    def test_malformed_records_report_the_file_and_line(self):
        for invalid in [
            {}, [], sample(wall_samples_per_second=float("nan")),
            sample(samples=1), sample(steps=False), sample(skipped_updates=11),
        ]:
            self.write(sample(), invalid)
            with self.assertRaisesRegex(ValueError, r"\.jsonl:2:"):
                report.summaries([self.path])
        self.path.write_text(json.dumps(sample()) + "\n{", encoding="utf-8")
        bad = subprocess.run(
            [sys.executable, "-S", report.__file__, str(self.path)],
            text=True, capture_output=True, timeout=30)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(".jsonl:2:", bad.stderr)
        self.assertEqual(bad.stdout, "")
        self.path.write_text("\n")
        with self.assertRaisesRegex(ValueError, "no benchmark"):
            report.summaries([self.path])


if __name__ == "__main__":
    unittest.main()
