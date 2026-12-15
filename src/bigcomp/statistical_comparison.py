"""Paired LoRA-cluster inference for prediction-file comparisons."""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .constants import METRICS, SCALES, TARGET_SHAPE
from .io_utils import iter_jsonl
from .targets import meaningful_target_mask


def _load_rows(path) -> Dict[Tuple[str, str], dict]:
    rows: Dict[Tuple[str, str], dict] = {}
    for row in iter_jsonl(path):
        if row.get("schema_version") != "bigcomp-prediction-v1":
            raise ValueError("Unsupported prediction schema in {}".format(path))
        if tuple(row.get("scales", ())) != SCALES:
            raise ValueError("Scale ordering differs in {}".format(path))
        if tuple(row.get("metrics", ())) != METRICS:
            raise ValueError("Metric ordering differs in {}".format(path))
        key = (str(row["model_id"]), str(row["prompt_type"]))
        if key in rows:
            raise ValueError("Duplicate prediction key {} in {}".format(key, path))
        target = np.asarray(row["target"], dtype=np.float64)
        prediction = np.asarray(row["prediction"], dtype=np.float64)
        if target.shape != TARGET_SHAPE or prediction.shape != TARGET_SHAPE:
            raise ValueError("Invalid target/prediction shape in {}".format(path))
        if not np.isfinite(target).all() or not np.isfinite(prediction).all():
            raise ValueError("Non-finite target/prediction in {}".format(path))
        rows[key] = {"target": target, "prediction": prediction}
    if not rows:
        raise ValueError("No predictions in {}".format(path))
    return rows


def _cluster_sse(
    proposed_path,
    baseline_path,
    train_scale: np.ndarray,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    proposed = _load_rows(proposed_path)
    baseline = _load_rows(baseline_path)
    if set(proposed) != set(baseline):
        missing_proposed = sorted(set(baseline) - set(proposed))
        missing_baseline = sorted(set(proposed) - set(baseline))
        raise ValueError(
            "Prediction keys differ; missing proposed={}, missing baseline={}".format(
                missing_proposed[:3], missing_baseline[:3]
            )
        )
    scale = np.asarray(train_scale, dtype=np.float64)
    if scale.shape != TARGET_SHAPE or np.any(scale <= 0.0):
        raise ValueError("train_scale must be positive with shape {}".format(TARGET_SHAPE))

    grouped: Dict[str, List[Tuple[str, str]]] = {}
    for key in proposed:
        grouped.setdefault(key[0], []).append(key)
    model_ids = sorted(grouped)
    proposed_sse = np.zeros((len(model_ids),) + TARGET_SHAPE, dtype=np.float64)
    baseline_sse = np.zeros_like(proposed_sse)
    counts = np.zeros(len(model_ids), dtype=np.int64)
    for model_index, model_id in enumerate(model_ids):
        keys = sorted(grouped[model_id])
        counts[model_index] = len(keys)
        for key in keys:
            left = proposed[key]
            right = baseline[key]
            if not np.array_equal(left["target"], right["target"]):
                raise ValueError("Targets differ for {}".format(key))
            proposed_error = (left["prediction"] - left["target"]) / scale
            baseline_error = (right["prediction"] - right["target"]) / scale
            proposed_sse[model_index] += proposed_error ** 2
            baseline_sse[model_index] += baseline_error ** 2
    if np.any(counts <= 0):
        raise RuntimeError("Every LoRA cluster must contain at least one prompt")
    return model_ids, proposed_sse, baseline_sse, counts


def _metric_vector(sse: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return aggregate plus four per-metric macro-cell NRMSE values."""

    sse = np.asarray(sse, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if sse.ndim == 3:
        sse = sse[None, ...]
    if counts.ndim == 1:
        counts = counts[None, ...]
    total_sse = sse.sum(axis=1)
    total_count = counts.sum(axis=1)[:, None, None]
    cell_nrmse = np.sqrt(total_sse / total_count)
    mask = meaningful_target_mask()
    aggregate = cell_nrmse[:, mask].mean(axis=1)
    per_metric = []
    for metric_index in range(len(METRICS)):
        per_metric.append(
            cell_nrmse[:, mask[:, metric_index], metric_index].mean(axis=1)
        )
    return np.stack([aggregate, *per_metric], axis=1)


def _holm_adjust(p_values: Iterable[float]) -> List[float]:
    values = np.asarray(list(p_values), dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, (count - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def compare_prediction_files(
    proposed_path,
    baseline_path,
    train_scale: np.ndarray,
    *,
    bootstrap_replicates: int = 20_000,
    permutation_replicates: int = 50_000,
    seed: int = 42,
    batch_size: int = 512,
) -> dict:
    """Compare methods while treating one LoRA and all its prompts as a cluster."""

    if min(bootstrap_replicates, permutation_replicates, batch_size) <= 0:
        raise ValueError("Replicate counts and batch_size must be positive")
    model_ids, proposed_sse, baseline_sse, counts = _cluster_sse(
        proposed_path, baseline_path, train_scale
    )
    observed_proposed = _metric_vector(proposed_sse, counts)[0]
    observed_baseline = _metric_vector(baseline_sse, counts)[0]
    observed_delta = observed_proposed - observed_baseline
    rng = np.random.default_rng(seed)
    metric_names = ["aggregate", *METRICS]

    bootstrap_delta = np.empty(
        (bootstrap_replicates, len(metric_names)), dtype=np.float64
    )
    model_count = len(model_ids)
    for start in range(0, bootstrap_replicates, batch_size):
        stop = min(start + batch_size, bootstrap_replicates)
        indices = rng.integers(0, model_count, size=(stop - start, model_count))
        proposed_values = _metric_vector(proposed_sse[indices], counts[indices])
        baseline_values = _metric_vector(baseline_sse[indices], counts[indices])
        bootstrap_delta[start:stop] = proposed_values - baseline_values

    permutation_delta = np.empty(
        (permutation_replicates, len(metric_names)), dtype=np.float64
    )
    for start in range(0, permutation_replicates, batch_size):
        stop = min(start + batch_size, permutation_replicates)
        swap = rng.integers(0, 2, size=(stop - start, model_count), dtype=np.int8)
        choose_baseline = swap.astype(bool)[..., None, None]
        proposed_permuted = np.where(
            choose_baseline, baseline_sse[None, ...], proposed_sse[None, ...]
        )
        baseline_permuted = np.where(
            choose_baseline, proposed_sse[None, ...], baseline_sse[None, ...]
        )
        repeated_counts = np.broadcast_to(counts, swap.shape)
        permutation_delta[start:stop] = _metric_vector(
            proposed_permuted, repeated_counts
        ) - _metric_vector(baseline_permuted, repeated_counts)

    entries = []
    raw_per_metric_p = []
    for index, name in enumerate(metric_names):
        delta = float(observed_delta[index])
        null = permutation_delta[:, index]
        two_sided = float(
            (np.count_nonzero(np.abs(null) >= abs(delta)) + 1)
            / (permutation_replicates + 1)
        )
        entry = {
            "metric": name,
            "proposed": float(observed_proposed[index]),
            "baseline": float(observed_baseline[index]),
            "delta_proposed_minus_baseline": delta,
            "relative_improvement": float(-delta / observed_baseline[index]),
            "bootstrap_95_ci": [
                float(np.quantile(bootstrap_delta[:, index], 0.025)),
                float(np.quantile(bootstrap_delta[:, index], 0.975)),
            ],
            "bootstrap_standard_error": float(
                np.std(bootstrap_delta[:, index], ddof=1)
            ),
            "bootstrap_probability_proposed_better": float(
                np.mean(bootstrap_delta[:, index] < 0.0)
            ),
            "permutation_p_two_sided": two_sided,
            "permutation_p_one_sided_proposed_better": float(
                (np.count_nonzero(null <= delta) + 1)
                / (permutation_replicates + 1)
            ),
        }
        entries.append(entry)
        if index > 0:
            raw_per_metric_p.append(two_sided)
    adjusted = _holm_adjust(raw_per_metric_p)
    for entry, adjusted_p in zip(entries[1:], adjusted):
        entry["permutation_p_two_sided_holm_4_metrics"] = adjusted_p

    return {
        "schema_version": "bigcomp-paired-lora-cluster-comparison-v1",
        "proposed_path": str(proposed_path),
        "baseline_path": str(baseline_path),
        "cluster_unit": "LoRA model; all prompts and target cells retained together",
        "model_count": model_count,
        "prompt_curve_count": int(counts.sum()),
        "prompt_counts_per_model": sorted(set(int(value) for value in counts)),
        "bootstrap_replicates": bootstrap_replicates,
        "permutation_replicates": permutation_replicates,
        "seed": seed,
        "delta_convention": "proposed - baseline; negative favors proposed",
        "results": entries,
    }


def compare_prediction_file_sets(
    proposed_paths: Sequence,
    baseline_paths: Sequence,
    train_scale: np.ndarray,
    *,
    bootstrap_replicates: int = 20_000,
    permutation_replicates: int = 50_000,
    seed: int = 42,
    batch_size: int = 256,
    strata_by_model: Optional[Mapping[str, str]] = None,
) -> dict:
    """Paired cluster inference for several matched training seeds.

    A bootstrap replicate samples test LoRAs once and applies that same sample to
    both methods and every training seed.  The statistic is the mean of the
    seed-level macro-cell NRMSE values.  A permutation swaps the two methods as
    a complete, all-seed LoRA cluster, preserving both method and seed pairing.
    """

    if len(proposed_paths) != len(baseline_paths) or not proposed_paths:
        raise ValueError("proposed_paths and baseline_paths must have equal nonzero length")
    if min(bootstrap_replicates, permutation_replicates, batch_size) <= 0:
        raise ValueError("Replicate counts and batch_size must be positive")

    proposed_runs = []
    baseline_runs = []
    reference_ids = None
    reference_counts = None
    for proposed_path, baseline_path in zip(proposed_paths, baseline_paths):
        model_ids, proposed_sse, baseline_sse, counts = _cluster_sse(
            proposed_path, baseline_path, train_scale
        )
        if reference_ids is None:
            reference_ids = model_ids
            reference_counts = counts
        elif model_ids != reference_ids or not np.array_equal(counts, reference_counts):
            raise ValueError("Test LoRA clusters differ across training seeds")
        proposed_runs.append(proposed_sse)
        baseline_runs.append(baseline_sse)

    assert reference_ids is not None and reference_counts is not None
    proposed = np.stack(proposed_runs, axis=0)
    baseline = np.stack(baseline_runs, axis=0)
    counts = reference_counts
    seed_count, model_count = proposed.shape[:2]
    metric_names = ["aggregate", *METRICS]

    proposed_by_seed = _metric_vector(
        proposed, np.broadcast_to(counts, (seed_count, model_count))
    )
    baseline_by_seed = _metric_vector(
        baseline, np.broadcast_to(counts, (seed_count, model_count))
    )
    observed_proposed = proposed_by_seed.mean(axis=0)
    observed_baseline = baseline_by_seed.mean(axis=0)
    observed_delta = observed_proposed - observed_baseline

    def mean_seed_metric(sse: np.ndarray, selected_counts: np.ndarray) -> np.ndarray:
        # sse: [seed, replicate, sampled_model, scale, metric]
        total_sse = sse.sum(axis=2)
        total_count = selected_counts.sum(axis=1)[None, :, None, None]
        cells = np.sqrt(total_sse / total_count)
        mask = meaningful_target_mask()
        values = [cells[..., mask].mean(axis=-1)]
        for metric_index in range(len(METRICS)):
            values.append(
                cells[..., mask[:, metric_index], metric_index].mean(axis=-1)
            )
        # [seed, replicate, metric] -> [replicate, metric]
        return np.stack(values, axis=-1).mean(axis=0)

    strata = None
    stratum_counts = None
    if strata_by_model is not None:
        missing = [model_id for model_id in reference_ids if model_id not in strata_by_model]
        if missing:
            raise ValueError("Missing strata for model IDs: {}".format(missing[:3]))
        grouped: Dict[str, np.ndarray] = {}
        for label in sorted({strata_by_model[model_id] for model_id in reference_ids}):
            grouped[str(label)] = np.asarray(
                [
                    index
                    for index, model_id in enumerate(reference_ids)
                    if strata_by_model[model_id] == label
                ],
                dtype=np.int64,
            )
        strata = grouped
        stratum_counts = {label: int(indices.size) for label, indices in grouped.items()}

    rng = np.random.default_rng(seed)
    bootstrap_delta = np.empty((bootstrap_replicates, len(metric_names)), dtype=np.float64)
    for start in range(0, bootstrap_replicates, batch_size):
        stop = min(start + batch_size, bootstrap_replicates)
        replicate_count = stop - start
        if strata is None:
            indices = rng.integers(0, model_count, size=(replicate_count, model_count))
        else:
            sampled_parts = []
            for stratum_indices in strata.values():
                positions = rng.integers(
                    0, len(stratum_indices), size=(replicate_count, len(stratum_indices))
                )
                sampled_parts.append(stratum_indices[positions])
            indices = np.concatenate(sampled_parts, axis=1)
        proposed_values = mean_seed_metric(proposed[:, indices], counts[indices])
        baseline_values = mean_seed_metric(baseline[:, indices], counts[indices])
        bootstrap_delta[start:stop] = proposed_values - baseline_values

    permutation_delta = np.empty((permutation_replicates, len(metric_names)), dtype=np.float64)
    repeated_counts = np.broadcast_to(counts, (batch_size, model_count))
    for start in range(0, permutation_replicates, batch_size):
        stop = min(start + batch_size, permutation_replicates)
        replicate_count = stop - start
        swap = rng.integers(0, 2, size=(replicate_count, model_count), dtype=np.int8)
        choose_baseline = swap.astype(bool)[None, ..., None, None]
        proposed_permuted = np.where(
            choose_baseline, baseline[:, None, ...], proposed[:, None, ...]
        )
        baseline_permuted = np.where(
            choose_baseline, proposed[:, None, ...], baseline[:, None, ...]
        )
        selected_counts = repeated_counts[:replicate_count]
        permutation_delta[start:stop] = mean_seed_metric(
            proposed_permuted, selected_counts
        ) - mean_seed_metric(baseline_permuted, selected_counts)

    entries = []
    raw_per_metric_p = []
    for index, name in enumerate(metric_names):
        delta = float(observed_delta[index])
        null = permutation_delta[:, index]
        two_sided = float(
            (np.count_nonzero(np.abs(null) >= abs(delta)) + 1)
            / (permutation_replicates + 1)
        )
        entry = {
            "metric": name,
            "proposed_mean_over_seeds": float(observed_proposed[index]),
            "baseline_mean_over_seeds": float(observed_baseline[index]),
            "delta_proposed_minus_baseline": delta,
            "relative_improvement": float(-delta / observed_baseline[index]),
            "bootstrap_95_ci": [
                float(np.quantile(bootstrap_delta[:, index], 0.025)),
                float(np.quantile(bootstrap_delta[:, index], 0.975)),
            ],
            "bootstrap_standard_error": float(np.std(bootstrap_delta[:, index], ddof=1)),
            "bootstrap_probability_proposed_better": float(
                np.mean(bootstrap_delta[:, index] < 0.0)
            ),
            "permutation_p_two_sided": two_sided,
            "permutation_p_one_sided_proposed_better": float(
                (np.count_nonzero(null <= delta) + 1) / (permutation_replicates + 1)
            ),
        }
        entries.append(entry)
        if index > 0:
            raw_per_metric_p.append(two_sided)
    for entry, adjusted_p in zip(entries[1:], _holm_adjust(raw_per_metric_p)):
        entry["permutation_p_two_sided_holm_4_metrics"] = adjusted_p

    return {
        "schema_version": "bigcomp-multiseed-paired-lora-cluster-comparison-v1",
        "proposed_paths": [str(path) for path in proposed_paths],
        "baseline_paths": [str(path) for path in baseline_paths],
        "seed_count": seed_count,
        "cluster_unit": "LoRA model; all prompts, target cells, and training seeds retained together",
        "statistic": "mean of seed-level meaningful macro-cell NRMSE",
        "model_count": model_count,
        "prompt_curve_count_per_seed": int(counts.sum()),
        "bootstrap_replicates": bootstrap_replicates,
        "permutation_replicates": permutation_replicates,
        "bootstrap_sampling": "stratified LoRA cluster" if strata is not None else "LoRA cluster",
        "stratum_counts": stratum_counts,
        "seed": seed,
        "delta_convention": "proposed - baseline; negative favors proposed",
        "proposed_by_seed": proposed_by_seed.tolist(),
        "baseline_by_seed": baseline_by_seed.tolist(),
        "metric_order": metric_names,
        "results": entries,
    }
