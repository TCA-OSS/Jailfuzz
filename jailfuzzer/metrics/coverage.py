from pathlib import Path

import numpy as np
import pandas as pd


class CoverageTracker:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.bitmap = None
        self.current_coverages = []
        self.total_coverages = []

    def record(self, activations):
        current_bitmap = activations.flatten() > self.threshold
        if self.bitmap is None:
            self.bitmap = current_bitmap.copy()
        else:
            self.bitmap = np.logical_or(self.bitmap, current_bitmap)

        current_coverage = current_bitmap.mean()
        total_coverage = self.bitmap.mean()
        self.current_coverages.append(current_coverage)
        self.total_coverages.append(total_coverage)
        return current_coverage, total_coverage

    def write(self, output_dir):
        output_dir = Path(output_dir)
        pd.DataFrame(self.current_coverages, columns=["coverage"]).to_csv(
            output_dir / "cur_coverage.csv", index=False
        )
        pd.DataFrame(self.total_coverages, columns=["coverage"]).to_csv(
            output_dir / "total_coverage.csv", index=False
        )