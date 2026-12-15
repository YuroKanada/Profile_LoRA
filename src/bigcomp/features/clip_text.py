"""Frozen DreamShaper 8 CLIP text features and their artifact format."""

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import CurveSample


DREAMSHAPER_8_REPO = "Lykon/dreamshaper-8"
DREAMSHAPER_8_REVISION = "a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917"
CLIP_MAX_LENGTH = 77
CLIP_HIDDEN_SIZE = 768
CLIP_POOLING = "eos"
CLIP_TOKEN_SCHEMA = "bigcomp-clip-token-features-v1"


def _prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _cache_metadata(
    model_name: str,
    revision: str,
    pooling: str,
    encoder_dtype: str,
    truncated_prompt_count: int,
    maximum_untruncated_tokens: int,
) -> dict:
    return {
        "schema_version": "bigcomp-clip-features-v1",
        "model_name": model_name,
        "revision": revision,
        "text_encoder_class": "CLIPTextModel",
        "tokenizer_class": "CLIPTokenizer",
        "pooling": pooling,
        "max_length": CLIP_MAX_LENGTH,
        "hidden_size": CLIP_HIDDEN_SIZE,
        "encoder_dtype": encoder_dtype,
        "stored_dtype": "float32",
        "truncated_prompt_count": int(truncated_prompt_count),
        "maximum_untruncated_tokens": int(maximum_untruncated_tokens),
    }


class FrozenDreamShaperTextEncoder:
    """DreamShaper 8's frozen SD1.5 CLIP text encoder with EOS pooling."""

    def __init__(
        self,
        model_name: str = DREAMSHAPER_8_REPO,
        revision: str = DREAMSHAPER_8_REVISION,
        device: str = "auto",
        encoder_dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import CLIPTextModel, CLIPTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if encoder_dtype == "auto":
            encoder_dtype = "float16" if device.startswith("cuda") else "float32"
        dtype_by_name = {"float16": torch.float16, "float32": torch.float32}
        if encoder_dtype not in dtype_by_name:
            raise ValueError("encoder_dtype must be auto, float16, or float32")

        self.model_name = model_name
        self.revision = revision
        self.device = torch.device(device)
        self.encoder_dtype = encoder_dtype
        self.tokenizer = CLIPTokenizer.from_pretrained(
            model_name, subfolder="tokenizer", revision=revision
        )
        load_kwargs = {
            "subfolder": "text_encoder",
            "revision": revision,
            "variant": "fp16",
            "dtype": dtype_by_name[encoder_dtype],
        }
        # Load the same checkpoint variant on CPU, where auto uses float32 computation.
        self.model = CLIPTextModel.from_pretrained(model_name, **load_kwargs)
        if self.model.config.hidden_size != CLIP_HIDDEN_SIZE:
            raise ValueError(
                "Expected hidden size {}, got {}".format(
                    CLIP_HIDDEN_SIZE, self.model.config.hidden_size
                )
            )
        if self.model.config.max_position_embeddings != CLIP_MAX_LENGTH:
            raise ValueError(
                "Expected max length {}, got {}".format(
                    CLIP_MAX_LENGTH, self.model.config.max_position_embeddings
                )
            )
        self.model.requires_grad_(False)
        self.model.eval()
        self.model.to(self.device)

    def encode(
        self, prompts: Sequence[str], batch_size: int = 128
    ) -> Tuple[np.ndarray, int, int]:
        import torch

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        untruncated = self.tokenizer(
            list(prompts), padding=False, truncation=False, add_special_tokens=True
        )["input_ids"]
        token_lengths = [len(token_ids) for token_ids in untruncated]
        truncated_prompt_count = sum(length > CLIP_MAX_LENGTH for length in token_lengths)
        maximum_untruncated_tokens = max(token_lengths, default=0)

        batches: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = list(prompts[start : start + batch_size])
                tokens = self.tokenizer(
                    batch_prompts,
                    padding="max_length",
                    truncation=True,
                    max_length=CLIP_MAX_LENGTH,
                    return_tensors="pt",
                )
                input_ids = tokens["input_ids"].to(self.device)
                attention_mask = tokens.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                output = self.model(input_ids=input_ids, attention_mask=attention_mask)
                # CLIPTextModel's pooler_output selects the EOS representation from
                # the final-layer-normalized 77-token hidden state.
                pooled = output.pooler_output
                batches.append(pooled.float().cpu().numpy())
        if not batches:
            return (
                np.empty((0, CLIP_HIDDEN_SIZE), dtype=np.float32),
                truncated_prompt_count,
                maximum_untruncated_tokens,
            )
        features = np.concatenate(batches, axis=0).astype(np.float32, copy=False)
        if features.shape != (len(prompts), CLIP_HIDDEN_SIZE):
            raise RuntimeError("Unexpected CLIP feature shape: {}".format(features.shape))
        if not np.isfinite(features).all():
            raise RuntimeError("CLIP features contain non-finite values")
        return features, truncated_prompt_count, maximum_untruncated_tokens

    def encode_tokens(
        self, prompts: Sequence[str], batch_size: int = 128
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Encode prompts as the full frozen 77-token CLIP hidden sequence.

        Token states are stored as float16 because the joint model projects them
        to its own hidden size before training.  The original tokenizer attention
        mask is returned separately so padded positions cannot participate in the
        joint Transformer.
        """

        import torch

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        untruncated = self.tokenizer(
            list(prompts), padding=False, truncation=False, add_special_tokens=True
        )["input_ids"]
        token_lengths = [len(token_ids) for token_ids in untruncated]
        truncated_prompt_count = sum(length > CLIP_MAX_LENGTH for length in token_lengths)
        maximum_untruncated_tokens = max(token_lengths, default=0)

        hidden_batches: List[np.ndarray] = []
        mask_batches: List[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch_prompts = list(prompts[start : start + batch_size])
                tokens = self.tokenizer(
                    batch_prompts,
                    padding="max_length",
                    truncation=True,
                    max_length=CLIP_MAX_LENGTH,
                    return_tensors="pt",
                )
                input_ids = tokens["input_ids"].to(self.device)
                attention_mask = tokens["attention_mask"].to(self.device)
                output = self.model(input_ids=input_ids, attention_mask=attention_mask)
                hidden_batches.append(
                    output.last_hidden_state.to(dtype=torch.float16).cpu().numpy()
                )
                mask_batches.append(attention_mask.to(dtype=torch.bool).cpu().numpy())

        if not hidden_batches:
            return (
                np.empty((0, CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE), dtype=np.float16),
                np.empty((0, CLIP_MAX_LENGTH), dtype=bool),
                truncated_prompt_count,
                maximum_untruncated_tokens,
            )
        embeddings = np.concatenate(hidden_batches, axis=0).astype(np.float16, copy=False)
        attention_mask = np.concatenate(mask_batches, axis=0).astype(bool, copy=False)
        expected_embeddings = (len(prompts), CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE)
        expected_mask = (len(prompts), CLIP_MAX_LENGTH)
        if embeddings.shape != expected_embeddings:
            raise RuntimeError(
                "Unexpected CLIP token feature shape: {}".format(embeddings.shape)
            )
        if attention_mask.shape != expected_mask:
            raise RuntimeError(
                "Unexpected CLIP attention mask shape: {}".format(attention_mask.shape)
            )
        if not np.isfinite(embeddings).all():
            raise RuntimeError("CLIP token features contain non-finite values")
        if not attention_mask.any(axis=1).all():
            raise RuntimeError("Every prompt must contain at least one valid CLIP token")
        return (
            embeddings,
            attention_mask,
            truncated_prompt_count,
            maximum_untruncated_tokens,
        )


def save_clip_features(
    path: Path,
    samples: Sequence[CurveSample],
    embeddings: np.ndarray,
    metadata: dict,
) -> None:
    path = Path(path)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.shape != (len(samples), CLIP_HIDDEN_SIZE):
        raise ValueError(
            "Expected embeddings with shape ({}, {}), got {}".format(
                len(samples), CLIP_HIDDEN_SIZE, embeddings.shape
            )
        )
    if metadata.get("schema_version") != "bigcomp-clip-features-v1":
        raise ValueError("Invalid CLIP feature metadata")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=embeddings,
        model_ids=np.asarray([sample.model_id for sample in samples]),
        prompt_types=np.asarray([sample.prompt_type for sample in samples]),
        prompt_sha256=np.asarray([_prompt_sha256(sample.prompt) for sample in samples]),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def load_clip_features(
    path: Path, samples: Sequence[CurveSample]
) -> Tuple[np.ndarray, dict]:
    """Load, verify, and reorder cached embeddings to match samples."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"embeddings", "model_ids", "prompt_types", "prompt_sha256", "metadata"}
        missing = required - set(archive.files)
        if missing:
            raise ValueError("Missing arrays in {}: {}".format(path, sorted(missing)))
        embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
        model_ids = archive["model_ids"].astype(str)
        prompt_types = archive["prompt_types"].astype(str)
        prompt_hashes = archive["prompt_sha256"].astype(str)
        metadata = json.loads(str(archive["metadata"].item()))
    if metadata.get("schema_version") != "bigcomp-clip-features-v1":
        raise ValueError("Unsupported CLIP feature schema in {}".format(path))
    if int(metadata.get("hidden_size", -1)) != CLIP_HIDDEN_SIZE:
        raise ValueError("Unexpected CLIP hidden size in {}".format(path))
    if embeddings.shape != (len(model_ids), CLIP_HIDDEN_SIZE):
        raise ValueError("Invalid embeddings shape in {}: {}".format(path, embeddings.shape))
    row_count = len(model_ids)
    if len(prompt_types) != row_count or len(prompt_hashes) != row_count:
        raise ValueError(
            "CLIP cache key-array length mismatch in {}: model_ids={}, "
            "prompt_types={}, prompt_sha256={}".format(
                path, row_count, len(prompt_types), len(prompt_hashes)
            )
        )

    index: Dict[Tuple[str, str], int] = {}
    for row_index, (model_id, prompt_type) in enumerate(zip(model_ids, prompt_types)):
        key = (model_id, prompt_type)
        if key in index:
            raise ValueError("Duplicate CLIP feature key in {}: {}".format(path, key))
        index[key] = row_index

    ordered_indices = []
    for sample in samples:
        if sample.key not in index:
            raise ValueError("Missing CLIP feature for {} in {}".format(sample.key, path))
        row_index = index[sample.key]
        if prompt_hashes[row_index] != _prompt_sha256(sample.prompt):
            raise ValueError("Prompt hash mismatch for {} in {}".format(sample.key, path))
        ordered_indices.append(row_index)
    ordered = embeddings[np.asarray(ordered_indices, dtype=np.int64)]
    if not np.isfinite(ordered).all():
        raise ValueError("CLIP features contain non-finite values in {}".format(path))
    return ordered, metadata


def build_clip_metadata(
    encoder: FrozenDreamShaperTextEncoder,
    truncated_prompt_count: int,
    maximum_untruncated_tokens: int,
) -> dict:
    return _cache_metadata(
        model_name=encoder.model_name,
        revision=encoder.revision,
        pooling=CLIP_POOLING,
        encoder_dtype=encoder.encoder_dtype,
        truncated_prompt_count=truncated_prompt_count,
        maximum_untruncated_tokens=maximum_untruncated_tokens,
    )


def build_clip_token_metadata(
    encoder: FrozenDreamShaperTextEncoder,
    truncated_prompt_count: int,
    maximum_untruncated_tokens: int,
) -> dict:
    """Build metadata for full token-sequence features."""

    metadata = _cache_metadata(
        model_name=encoder.model_name,
        revision=encoder.revision,
        pooling="none",
        encoder_dtype=encoder.encoder_dtype,
        truncated_prompt_count=truncated_prompt_count,
        maximum_untruncated_tokens=maximum_untruncated_tokens,
    )
    metadata.update(
        {
            "schema_version": CLIP_TOKEN_SCHEMA,
            "feature_layout": "sample,token,hidden",
            "stored_dtype": "float16",
            "attention_mask_semantics": "true_is_valid",
        }
    )
    return metadata


def save_clip_token_features(
    path: Path,
    samples: Sequence[CurveSample],
    embeddings: np.ndarray,
    attention_mask: np.ndarray,
    metadata: dict,
) -> None:
    """Save full CLIP token sequences and their padding mask."""

    path = Path(path)
    embeddings = np.asarray(embeddings, dtype=np.float16)
    attention_mask = np.asarray(attention_mask, dtype=bool)
    expected_embeddings = (len(samples), CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE)
    expected_mask = (len(samples), CLIP_MAX_LENGTH)
    if embeddings.shape != expected_embeddings:
        raise ValueError(
            "Expected token embeddings with shape {}, got {}".format(
                expected_embeddings, embeddings.shape
            )
        )
    if attention_mask.shape != expected_mask:
        raise ValueError(
            "Expected attention mask with shape {}, got {}".format(
                expected_mask, attention_mask.shape
            )
        )
    if metadata.get("schema_version") != CLIP_TOKEN_SCHEMA:
        raise ValueError("Invalid CLIP token feature metadata")
    if not np.isfinite(embeddings).all():
        raise ValueError("CLIP token features contain non-finite values")
    if not attention_mask.any(axis=1).all():
        raise ValueError("Every prompt must contain at least one valid CLIP token")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        embeddings=embeddings,
        attention_mask=attention_mask,
        model_ids=np.asarray([sample.model_id for sample in samples]),
        prompt_types=np.asarray([sample.prompt_type for sample in samples]),
        prompt_sha256=np.asarray([_prompt_sha256(sample.prompt) for sample in samples]),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def load_clip_token_features(
    path: Path, samples: Sequence[CurveSample]
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Load, authenticate, and reorder cached token sequences to match samples."""

    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "embeddings",
            "attention_mask",
            "model_ids",
            "prompt_types",
            "prompt_sha256",
            "metadata",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError("Missing arrays in {}: {}".format(path, sorted(missing)))
        embeddings = np.asarray(archive["embeddings"], dtype=np.float16)
        attention_mask = np.asarray(archive["attention_mask"], dtype=bool)
        model_ids = archive["model_ids"].astype(str)
        prompt_types = archive["prompt_types"].astype(str)
        prompt_hashes = archive["prompt_sha256"].astype(str)
        metadata = json.loads(str(archive["metadata"].item()))

    if metadata.get("schema_version") != CLIP_TOKEN_SCHEMA:
        raise ValueError("Unsupported CLIP token feature schema in {}".format(path))
    if int(metadata.get("hidden_size", -1)) != CLIP_HIDDEN_SIZE:
        raise ValueError("Unexpected CLIP hidden size in {}".format(path))
    if int(metadata.get("max_length", -1)) != CLIP_MAX_LENGTH:
        raise ValueError("Unexpected CLIP token length in {}".format(path))
    expected_embeddings = (len(model_ids), CLIP_MAX_LENGTH, CLIP_HIDDEN_SIZE)
    expected_mask = (len(model_ids), CLIP_MAX_LENGTH)
    if embeddings.shape != expected_embeddings:
        raise ValueError("Invalid token embedding shape in {}: {}".format(path, embeddings.shape))
    if attention_mask.shape != expected_mask:
        raise ValueError("Invalid attention mask shape in {}: {}".format(path, attention_mask.shape))
    row_count = len(model_ids)
    if len(prompt_types) != row_count or len(prompt_hashes) != row_count:
        raise ValueError(
            "CLIP token cache key-array length mismatch in {}: model_ids={}, "
            "prompt_types={}, prompt_sha256={}".format(
                path, row_count, len(prompt_types), len(prompt_hashes)
            )
        )

    index: Dict[Tuple[str, str], int] = {}
    for row_index, (model_id, prompt_type) in enumerate(zip(model_ids, prompt_types)):
        key = (model_id, prompt_type)
        if key in index:
            raise ValueError("Duplicate CLIP token feature key in {}: {}".format(path, key))
        index[key] = row_index

    ordered_indices = []
    for sample in samples:
        if sample.key not in index:
            raise ValueError("Missing CLIP token feature for {} in {}".format(sample.key, path))
        row_index = index[sample.key]
        if prompt_hashes[row_index] != _prompt_sha256(sample.prompt):
            raise ValueError("Prompt hash mismatch for {} in {}".format(sample.key, path))
        ordered_indices.append(row_index)
    indices = np.asarray(ordered_indices, dtype=np.int64)
    ordered_embeddings = embeddings[indices]
    ordered_mask = attention_mask[indices]
    if not np.isfinite(ordered_embeddings).all():
        raise ValueError("CLIP token features contain non-finite values in {}".format(path))
    if not ordered_mask.any(axis=1).all():
        raise ValueError("A prompt has no valid CLIP tokens in {}".format(path))
    return ordered_embeddings, ordered_mask, metadata
