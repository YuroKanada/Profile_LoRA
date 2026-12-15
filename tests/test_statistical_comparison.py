import tempfile
import unittest
from pathlib import Path

import numpy as np

from bigcomp.constants import METRICS, SCALES, TARGET_SHAPE
from bigcomp.io_utils import write_jsonl
from bigcomp.statistical_comparison import compare_prediction_files


class StatisticalComparisonTests(unittest.TestCase):
    def test_identical_predictions_have_zero_paired_difference(self):
        rows = []
        for model_id in ("a", "b", "c"):
            for prompt_type in ("p0", "p1"):
                target = np.arange(np.prod(TARGET_SHAPE), dtype=float).reshape(
                    TARGET_SHAPE
                )
                prediction = target + (0.1 if model_id == "a" else -0.2)
                rows.append(
                    {
                        "schema_version": "bigcomp-prediction-v1",
                        "method": "same",
                        "model_id": model_id,
                        "prompt_type": prompt_type,
                        "scales": list(SCALES),
                        "metrics": list(METRICS),
                        "target": target.tolist(),
                        "prediction": prediction.tolist(),
                    }
                )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(path, rows)
            report = compare_prediction_files(
                path,
                path,
                np.ones(TARGET_SHAPE),
                bootstrap_replicates=50,
                permutation_replicates=100,
                seed=7,
                batch_size=16,
            )
        self.assertEqual(report["model_count"], 3)
        self.assertEqual(report["prompt_curve_count"], 6)
        for result in report["results"]:
            self.assertEqual(result["delta_proposed_minus_baseline"], 0.0)
            self.assertEqual(result["bootstrap_95_ci"], [0.0, 0.0])
            self.assertEqual(result["permutation_p_two_sided"], 1.0)


if __name__ == "__main__":
    unittest.main()
