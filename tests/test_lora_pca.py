import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bigcomp.features.lora_pca import (
    load_category_order,
    load_lora_pca_tokens,
    reorder_lora_pca_tokens,
)


class LoraPcaLoaderTests(unittest.TestCase):
    categories = ("layer_a.", "layer_b.")
    model_ids = ("m2", "m1", "m3")
    dimension = 4

    def _make_artifacts(self, root):
        order_path = root / "category_order.json"
        scores_dir = root / "scores"
        scores_dir.mkdir()
        order_path.write_text(json.dumps(list(self.categories)), encoding="utf-8")
        for layer_index, category in enumerate(self.categories):
            vectors = (
                np.arange(len(self.model_ids) * self.dimension, dtype=np.float32)
                .reshape(len(self.model_ids), self.dimension)
                + layer_index * 100
            )
            np.savez(
                scores_dir / "{:03d}_{}.npz".format(layer_index, category[:-1]),
                vectors=vectors,
                model_ids=np.asarray(self.model_ids),
                category=np.asarray(category),
            )
        return order_path, scores_dir

    def _load(self, scores_dir, order_path, requested_model_ids=None):
        return load_lora_pca_tokens(
            scores_dir,
            order_path,
            requested_model_ids=requested_model_ids,
            expected_num_layers=2,
            expected_dim=self.dimension,
        )

    def test_loads_category_order_and_reorders_during_assembly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path, scores_dir = self._make_artifacts(root)
            tokens, model_ids = self._load(scores_dir, order_path)
            selected, selected_ids = self._load(
                scores_dir, order_path, requested_model_ids=("m3", "m1")
            )

        self.assertEqual(model_ids, self.model_ids)
        self.assertEqual(tokens.shape, (3, 2, self.dimension))
        self.assertEqual(tokens.dtype, np.float32)
        np.testing.assert_array_equal(tokens[:, 0, :], np.arange(12).reshape(3, 4))
        np.testing.assert_array_equal(tokens[:, 1, :], np.arange(12).reshape(3, 4) + 100)
        self.assertEqual(selected_ids, ("m3", "m1"))
        np.testing.assert_array_equal(selected, tokens[[2, 1]])

    def test_reorder_api_avoids_copy_for_identity_and_contiguous_slice(self):
        tokens = np.arange(3 * 2 * 4, dtype=np.float32).reshape(3, 2, 4)
        identity, identity_ids = reorder_lora_pca_tokens(
            tokens, self.model_ids, self.model_ids
        )
        contiguous, contiguous_ids = reorder_lora_pca_tokens(
            tokens, self.model_ids, ("m1", "m3")
        )
        permuted, permuted_ids = reorder_lora_pca_tokens(
            tokens, self.model_ids, ("m3", "m2")
        )

        self.assertIs(identity, tokens)
        self.assertTrue(np.shares_memory(contiguous, tokens))
        self.assertFalse(np.shares_memory(permuted, tokens))
        self.assertEqual(identity_ids, self.model_ids)
        self.assertEqual(contiguous_ids, ("m1", "m3"))
        self.assertEqual(permuted_ids, ("m3", "m2"))

    def test_rejects_category_and_serial_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path, scores_dir = self._make_artifacts(root)
            second = scores_dir / "001_layer_b.npz"
            with np.load(second, allow_pickle=False) as archive:
                vectors = archive["vectors"]
                model_ids = archive["model_ids"]
            np.savez(
                second,
                vectors=vectors,
                model_ids=model_ids,
                category=np.asarray("wrong_category."),
            )
            with self.assertRaisesRegex(ValueError, "Category mismatch"):
                self._load(scores_dir, order_path)

            second.rename(scores_dir / "009_layer_b.npz")
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                self._load(scores_dir, order_path)

    def test_rejects_layer_model_id_order_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path, scores_dir = self._make_artifacts(root)
            second = scores_dir / "001_layer_b.npz"
            with np.load(second, allow_pickle=False) as archive:
                vectors = archive["vectors"]
                category = archive["category"]
            np.savez(
                second,
                vectors=vectors,
                model_ids=np.asarray(("m1", "m2", "m3")),
                category=category,
            )
            with self.assertRaisesRegex(ValueError, "model_id order mismatch"):
                self._load(scores_dir, order_path)

    def test_rejects_bad_shape_nonfinite_and_duplicate_ids(self):
        cases = ("shape", "nonfinite", "duplicate")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                order_path, scores_dir = self._make_artifacts(root)
                first = scores_dir / "000_layer_a.npz"
                with np.load(first, allow_pickle=False) as archive:
                    vectors = archive["vectors"].copy()
                    model_ids = archive["model_ids"].copy()
                    category = archive["category"].copy()
                if case == "shape":
                    vectors = vectors[:, :-1]
                    expected_message = "Invalid vectors shape"
                elif case == "nonfinite":
                    vectors[0, 0] = np.nan
                    expected_message = "Non-finite PCA value"
                else:
                    model_ids[1] = model_ids[0]
                    expected_message = "Duplicate model_id"
                np.savez(
                    first,
                    vectors=vectors,
                    model_ids=model_ids,
                    category=category,
                )
                with self.assertRaisesRegex(ValueError, expected_message):
                    self._load(scores_dir, order_path)

    def test_rejects_duplicate_categories_and_invalid_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order_path, scores_dir = self._make_artifacts(root)
            order_path.write_text(
                json.dumps(["layer_a.", "layer_a."]), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "Duplicate category"):
                load_category_order(order_path, expected_num_layers=2)

            order_path.write_text(json.dumps(list(self.categories)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate model_id"):
                self._load(
                    scores_dir,
                    order_path,
                    requested_model_ids=("m1", "m1"),
                )
            with self.assertRaisesRegex(ValueError, "absent"):
                self._load(
                    scores_dir,
                    order_path,
                    requested_model_ids=("missing",),
                )

            order_path.write_text(json.dumps(["../outside."]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "safe score filename"):
                load_category_order(order_path, expected_num_layers=1)


if __name__ == "__main__":
    unittest.main()
