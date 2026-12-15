import unittest

import numpy as np

from bigcomp.cli.reduce_pca_scores import leading_coordinates


class PcaReductionTest(unittest.TestCase):
    def test_leading_coordinates_restart_at_each_chunk(self):
        np.testing.assert_array_equal(
            leading_coordinates([[0, 10, 4], [10, 20, 4]], 8, 4),
            [0, 1, 4, 5],
        )

    def test_bad_layout_is_rejected(self):
        with self.assertRaises(ValueError):
            leading_coordinates([[0, 10, 4], [11, 20, 4]], 8, 4)


if __name__ == "__main__":
    unittest.main()
