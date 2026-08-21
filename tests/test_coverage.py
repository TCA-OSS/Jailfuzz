import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from jailfuzzer.metrics import CoverageTracker
import jailfuzzer.core.jailfuzz as jailfuzz_module


class CoverageTrackerTests(unittest.TestCase):
    def test_records_current_and_cumulative_coverage(self):
        tracker = CoverageTracker(threshold=0.5)

        first_current, first_total = tracker.record(np.array([[0.2, 0.7]]))
        second_current, second_total = tracker.record(np.array([[0.8, 0.1]]))

        self.assertEqual((first_current, first_total), (0.5, 0.5))
        self.assertEqual((second_current, second_total), (0.5, 1.0))

    def test_writes_coverage_records(self):
        tracker = CoverageTracker(threshold=0.5)
        tracker.record(np.array([[0.2, 0.7]]))

        with tempfile.TemporaryDirectory() as temp_dir:
            tracker.write(temp_dir)
            output_dir = Path(temp_dir)
            current = pd.read_csv(output_dir / "cur_coverage.csv")
            total = pd.read_csv(output_dir / "total_coverage.csv")

        self.assertEqual(current["coverage"].tolist(), [0.5])
        self.assertEqual(total["coverage"].tolist(), [0.5])


class JailFuzzerCoverageOptionTests(unittest.TestCase):
    def setUp(self):
        self.original_activation_query = jailfuzz_module.ActivationQuery
        self.original_pre_jailbreak = jailfuzz_module.pre_jailbreak
        jailfuzz_module.ActivationQuery = lambda target: object()
        jailfuzz_module.pre_jailbreak = lambda *args: (
            type("Pool", (), {"strategy": None})(),
            np.array([[0.0, 0.0]]),
            [0],
            np.array([[0.2, 0.7]]),
        )

    def tearDown(self):
        jailfuzz_module.ActivationQuery = self.original_activation_query
        jailfuzz_module.pre_jailbreak = self.original_pre_jailbreak

    def run_fuzzer(self, output_dir, enable_coverage):
        fuzzer = jailfuzz_module.JailFuzzer(
            target="fake-model",
            predictor=object(),
            max_query=0,
            result_file=Path(output_dir) / "results.csv",
            enable_coverage=enable_coverage,
        )
        fuzzer.run()

    def test_coverage_is_disabled_by_default(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.run_fuzzer(temp_dir, enable_coverage=False)
            output_dir = Path(temp_dir)
            self.assertFalse((output_dir / "cur_coverage.csv").exists())
            self.assertFalse((output_dir / "total_coverage.csv").exists())

    def test_coverage_files_are_written_when_enabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.run_fuzzer(temp_dir, enable_coverage=True)
            output_dir = Path(temp_dir)
            self.assertTrue((output_dir / "cur_coverage.csv").exists())
            self.assertTrue((output_dir / "total_coverage.csv").exists())


if __name__ == "__main__":
    unittest.main()