import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bigcomp.constants import METRICS, SCALES
from bigcomp.data import CurveSample
from bigcomp.features.clip_text import (
    CLIP_HIDDEN_SIZE,
    CLIP_MAX_LENGTH,
    CLIP_TOKEN_SCHEMA,
    load_clip_token_features,
    save_clip_token_features,
)


def _sample(model_id: str, prompt: str) -> CurveSample:
    return CurveSample(
        model_id=model_id,
        prompt_type="minimal",
        prompt=prompt,
        target=np.zeros((len(SCALES), len(METRICS)), dtype=np.float64),
    )


class ClipTokenFeatureTests(unittest.TestCase):
    def test_round_trip_reorders_and_preserves_float16(self):
        samples = [_sample("one", "first"), _sample("two", "second")]
        value_count = len(samples) * CLIP_MAX_LENGTH * CLIP_HIDDEN_SIZE
        embeddings = (np.arange(value_count, dtype=np.float32) % 1024).astype(
            np.float16
        ).reshape(len(samples), CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE)
        attention_mask = np.zeros((len(samples), CLIP_MAX_LENGTH), dtype=bool)
        attention_mask[0, :3] = True
        attention_mask[1, :5] = True
        metadata = {
            "schema_version": CLIP_TOKEN_SCHEMA,
            "hidden_size": CLIP_HIDDEN_SIZE,
            "max_length": CLIP_MAX_LENGTH,
            "stored_dtype": "float16",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.npz"
            save_clip_token_features(
                path, samples, embeddings, attention_mask, metadata
            )
            loaded, loaded_mask, loaded_metadata = load_clip_token_features(
                path, list(reversed(samples))
            )
        self.assertEqual(loaded.dtype, np.float16)
        np.testing.assert_array_equal(loaded[0], embeddings[1])
        np.testing.assert_array_equal(loaded_mask[0], attention_mask[1])
        self.assertEqual(loaded_metadata["schema_version"], CLIP_TOKEN_SCHEMA)

    def test_prompt_hash_mismatch_is_rejected(self):
        samples = [_sample("one", "original")]
        embeddings = np.zeros(
            (1, CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE), dtype=np.float16
        )
        attention_mask = np.ones((1, CLIP_MAX_LENGTH), dtype=bool)
        metadata = {
            "schema_version": CLIP_TOKEN_SCHEMA,
            "hidden_size": CLIP_HIDDEN_SIZE,
            "max_length": CLIP_MAX_LENGTH,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.npz"
            save_clip_token_features(
                path, samples, embeddings, attention_mask, metadata
            )
            with self.assertRaisesRegex(ValueError, "Prompt hash mismatch"):
                load_clip_token_features(path, [_sample("one", "changed")])

    def test_mismatched_key_array_lengths_are_rejected(self):
        samples = [_sample("one", "original")]
        metadata = {
            "schema_version": CLIP_TOKEN_SCHEMA,
            "hidden_size": CLIP_HIDDEN_SIZE,
            "max_length": CLIP_MAX_LENGTH,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.npz"
            np.savez(
                path,
                embeddings=np.zeros(
                    (1, CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE), dtype=np.float16
                ),
                attention_mask=np.ones((1, CLIP_MAX_LENGTH), dtype=bool),
                model_ids=np.asarray(["one"]),
                prompt_types=np.asarray([], dtype=str),
                prompt_sha256=np.asarray(["unused"]),
                metadata=np.asarray(json.dumps(metadata)),
            )
            with self.assertRaisesRegex(ValueError, "key-array length mismatch"):
                load_clip_token_features(path, samples)


if __name__ == "__main__":
    unittest.main()
