import tempfile
import unittest
from pathlib import Path

import numpy as np

from bigcomp.constants import METRICS, SCALES
from bigcomp.metrics import evaluate_arrays
from bigcomp.tracking import (
    log_joint_curve_epoch,
    log_training_epoch,
    update_regression_summary,
)


class FakeRun:
    def __init__(self):
        self.logged = []
        self.summary = {}

    def log(self, payload, step=None):
        self.logged.append((payload, step))


class TrackingTests(unittest.TestCase):
    def test_joint_log_contains_exactly_the_three_requested_series(self):
        run = FakeRun()
        log_joint_curve_epoch(
            run,
            epoch=2,
            train_loss=0.5,
            train_curve_nrmse=0.6,
            validation_curve_nrmse=0.7,
        )
        payload, step = run.logged[0]
        self.assertEqual(step, 2)
        self.assertEqual(
            set(payload),
            {"epoch", "train/loss", "train/curve_nrmse", "val/curve_nrmse"},
        )

    def test_epoch_log_has_only_named_training_and_diagnostic_values(self):
        run = FakeRun()
        log_training_epoch(
            run,
            epoch=3,
            train_masked_standardized_mse=0.8,
            validation_masked_standardized_mse=0.9,
            gradient_norm_before_clip=1.2,
            peak_gpu_memory_mb=2048.0,
        )
        payload, step = run.logged[0]
        self.assertEqual(step, 3)
        self.assertEqual(
            set(payload),
            {
                "epoch",
                "train/masked_standardized_mse",
                "validation/masked_standardized_mse",
                "diagnostics/gradient_norm_before_clip",
                "diagnostics/peak_gpu_memory_gib",
            },
        )
        self.assertEqual(payload["diagnostics/peak_gpu_memory_gib"], 2.0)

    def test_final_results_are_summary_only_and_use_one_error_definition(self):
        targets = np.zeros((2, len(SCALES), len(METRICS)), dtype=np.float64)
        predictions = np.zeros_like(targets)
        report = evaluate_arrays(targets, predictions, np.ones(targets.shape[1:]))
        run = FakeRun()
        with tempfile.TemporaryDirectory() as directory:
            update_regression_summary(
                run,
                report=report,
                best_epoch=4,
                best_validation_loss=0.7,
                artifact_dir=Path(directory),
                amp_mode="bfloat16",
            )
        self.assertFalse(run.logged)
        self.assertEqual(run.summary["result/primary_macro_cell_nrmse"], 0.0)
        self.assertEqual(run.summary["selection/best_epoch"], 4)
        for metric in METRICS:
            self.assertIn(
                "result/per_metric/{}/macro_cell_nrmse".format(metric),
                run.summary,
            )
        self.assertNotIn("evaluation/rmse_raw", run.summary)
        self.assertNotIn("evaluation/macro_cell_nrmse_20", run.summary)


if __name__ == "__main__":
    unittest.main()
