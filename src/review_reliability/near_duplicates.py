"""Authored planted-truth benchmark for fuzzy duplicate diagnostics."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations
from statistics import fmean

from review_reliability.data import normalize_text
from review_reliability.public_safety import assert_aggregate_report_safe

CHARACTER_NGRAM_SIZE = 3
PRIMARY_JACCARD_THRESHOLD = 0.45
JACCARD_THRESHOLD_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
DEVELOPMENT_SEEDS = (1701, 2903, 4111, 5323)
EVALUATION_SEEDS = (6203, 7307, 8419, 9521, 10627, 11731, 12821, 13931)
FAMILIES_PER_SEED = 60
BACKGROUND_ROWS_PER_SEED = 120
ROWS_PER_SEED = FAMILIES_PER_SEED * 3 + BACKGROUND_ROWS_PER_SEED
FUZZY_POSITIVE_PAIRS_PER_SEED = FAMILIES_PER_SEED
CONTRAST_NEGATIVE_PAIRS_PER_SEED = FAMILIES_PER_SEED * 2
NULL_CONTROL_DRAWS = 1_000
SEED_BOOTSTRAP_DRAWS = 10_000
THRESHOLD_SELECTION_MIN_COMPONENT_PRECISION = 0.95
SYNTHETIC_ADOPTION_MIN_COMPONENT_RECALL = 0.80

_TRANSFORMATIONS = (
    "neutral_insertion",
    "single_token_typo",
    "phrase_substitution",
    "clause_reorder",
    "context_deletion",
)
_PRODUCTS = (
    "portable phone charger",
    "blue desk lamp",
    "steel water bottle",
    "wireless headset",
    "commuter backpack",
    "electric kettle",
    "skin cream pump",
    "compact keyboard",
    "travel umbrella",
    "ceramic space heater",
    "cordless drill",
    "glass storage jar",
    "folding step stool",
    "running watch",
    "cotton duvet cover",
    "stainless lunch box",
    "rechargeable flashlight",
    "laptop sleeve",
    "bathroom scale",
    "travel coffee mug",
    "office chair cushion",
    "air purifier filter",
    "garden hose nozzle",
    "baby monitor camera",
    "kitchen timer",
    "pet water fountain",
    "shower curtain liner",
    "insulated grocery bag",
    "digital alarm clock",
    "magnetic phone mount",
)
_ISSUES = (
    (
        "power_failure",
        "stopped working after light use",
        "quit working after only light use",
        "kept working through regular use",
    ),
    (
        "seal_leak",
        "leaked around the seal",
        "started leaking beside the seal",
        "remained sealed without leaks",
    ),
    (
        "joint_crack",
        "cracked near the main joint",
        "split beside the main joint",
        "stayed intact at the main joint",
    ),
    (
        "motion_jam",
        "became stuck during use",
        "jammed while being used",
        "moved smoothly during use",
    ),
    (
        "rattle",
        "made a rattling noise during operation",
        "started rattling while operating",
        "remained quiet during operation",
    ),
    (
        "power_interruption",
        "lost power unexpectedly",
        "shut off without warning",
        "stayed powered without interruption",
    ),
    (
        "assembly_instability",
        "felt loose after assembly",
        "became unstable once assembled",
        "felt secure after assembly",
    ),
    (
        "size_mismatch",
        "did not match the listed size",
        "fit differently from the listed size",
        "matched the listed size",
    ),
)
_TIMES = (
    "three days",
    "one week",
    "two weeks",
    "the first month",
    "several routine uses",
    "a short trial",
)
_CONTEXTS = (
    "the outer package looked ordinary",
    "the instructions were easy to follow",
    "delivery timing was unremarkable",
    "the listed color was correct",
    "the item arrived on schedule",
    "the box showed no visible damage",
)
_ALTERNATE_CONTEXTS = (
    "the shipping box still looked normal",
    "the directions were otherwise clear",
    "the delivery itself was routine",
    "the color still matched the listing",
    "the order had arrived on time",
    "there was no damage on the carton",
)
_BACKGROUND_OUTCOMES = (
    "fit the intended space without adjustment",
    "was easy to clean after ordinary use",
    "felt comfortable during a routine trial",
    "matched the basic description on arrival",
)


@dataclass(frozen=True)
class _PlantedText:
    text: str
    truth_family: str
    transformation: str
    contrast_family: str | None = None
    hard_negative_kind: str | None = None


@dataclass(frozen=True)
class _PairRecord:
    left_index: int
    right_index: int
    true_duplicate: bool
    contrast_negative: bool
    hard_negative_kind: str | None
    normalized_exact: bool
    token_set_equality: bool
    similarity: float


@dataclass(frozen=True)
class _SeedRun:
    seed: int
    rows: tuple[_PlantedText, ...]
    pairs: tuple[_PairRecord, ...]
    threshold_results: tuple[dict[str, object], ...]
    equality_baselines: dict[str, dict[str, object]]
    fixture_hash: str
    contract_checks: dict[str, bool]


def _stable_digest(*parts: object) -> bytes:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _stable_index(size: int, *parts: object) -> int:
    if size <= 0:
        raise ValueError("size must be positive")
    return int.from_bytes(_stable_digest(*parts)[:8], "big") % size


def _ranked(values: Sequence[object], *, seed: int, namespace: str) -> list[object]:
    return sorted(values, key=lambda value: _stable_digest(namespace, seed, value))


def _typo(value: str, *, seed: int, family_index: int) -> str:
    tokens = value.split()
    eligible = [index for index, token in enumerate(tokens) if len(token) >= 4]
    token_index = eligible[_stable_index(len(eligible), "typo-token", seed, family_index)]
    token = tokens[token_index]
    swap_index = 1 + _stable_index(len(token) - 2, "typo-char", seed, family_index)
    chars = list(token)
    chars[swap_index], chars[swap_index + 1] = chars[swap_index + 1], chars[swap_index]
    tokens[token_index] = "".join(chars)
    return " ".join(tokens)


def _variant_text(
    *,
    product: str,
    issue: str,
    issue_synonym: str,
    time: str,
    context: str,
    alternate_context: str,
    transformation: str,
    seed: int,
    family_index: int,
) -> str:
    if transformation == "neutral_insertion":
        return (
            f"after only {time} my {product} {issue_synonym}; "
            f"{alternate_context} again"
        )
    if transformation == "single_token_typo":
        misspelled_product = _typo(product, seed=seed, family_index=family_index)
        return f"after {time} the {misspelled_product} {issue}; {alternate_context}"
    if transformation == "phrase_substitution":
        return f"after {time} my {product} {issue_synonym}; {context}"
    if transformation == "clause_reorder":
        return f"{alternate_context}; my {product} {issue_synonym} after {time}"
    if transformation == "context_deletion":
        return f"the {product} {issue_synonym} after {time}"
    raise ValueError(f"Unknown transformation: {transformation}")


def _generate_planted_fixture(seed: int) -> tuple[_PlantedText, ...]:
    family_candidates = [
        (product_index, issue_index)
        for product_index in range(len(_PRODUCTS))
        for issue_index in range(len(_ISSUES))
    ]
    selected = _ranked(
        family_candidates,
        seed=seed,
        namespace="planted-families",
    )[:FAMILIES_PER_SEED]

    rows: list[_PlantedText] = []
    for family_index, candidate in enumerate(selected):
        product_index, issue_index = candidate
        product = _PRODUCTS[product_index]
        issue_kind, issue, issue_synonym, opposite = _ISSUES[issue_index]
        time = _TIMES[_stable_index(len(_TIMES), "time", seed, family_index)]
        context_index = _stable_index(len(_CONTEXTS), "context", seed, family_index)
        context = _CONTEXTS[context_index]
        alternate_context = _ALTERNATE_CONTEXTS[context_index]
        transformation = _TRANSFORMATIONS[family_index % len(_TRANSFORMATIONS)]
        family = f"family_{family_index:03d}"
        base = f"after {time} the {product} {issue}; {context}"
        variant = _variant_text(
            product=product,
            issue=issue,
            issue_synonym=issue_synonym,
            time=time,
            context=context,
            alternate_context=alternate_context,
            transformation=transformation,
            seed=seed,
            family_index=family_index,
        )
        contrast = f"after {time} the {product} {opposite}; {context}"
        rows.extend(
            (
                _PlantedText(base, family, "base"),
                _PlantedText(variant, family, transformation),
                _PlantedText(
                    contrast,
                    f"contrast_{family_index:03d}",
                    "hard_negative",
                    contrast_family=family,
                    hard_negative_kind=issue_kind,
                ),
            )
        )

    background_candidates = [
        (product_index, outcome_index)
        for product_index in range(len(_PRODUCTS))
        for outcome_index in range(len(_BACKGROUND_OUTCOMES))
    ]
    background_order = _ranked(
        background_candidates,
        seed=seed,
        namespace="background",
    )
    for background_index, candidate in enumerate(
        background_order[:BACKGROUND_ROWS_PER_SEED]
    ):
        product_index, outcome_index = candidate
        product = _PRODUCTS[product_index]
        outcome = _BACKGROUND_OUTCOMES[outcome_index]
        context = _ALTERNATE_CONTEXTS[
            _stable_index(len(_ALTERNATE_CONTEXTS), "background-context", seed, candidate)
        ]
        rows.append(
            _PlantedText(
                f"for a routine order the {product} {outcome}; {context}",
                f"background_{background_index:03d}",
                "background_singleton",
            )
        )

    return tuple(_ranked(rows, seed=seed, namespace="fixture-row-order"))


def character_ngrams(value: object, *, ngram_size: int = CHARACTER_NGRAM_SIZE) -> set[str]:
    """Return padded unique character n-grams after public text normalization."""

    if ngram_size <= 0:
        raise ValueError("ngram_size must be positive")
    normalized = normalize_text(value)
    if not normalized:
        return set()
    padding = " " * (ngram_size - 1)
    padded = f"{padding}{normalized}{padding}"
    return {
        padded[index : index + ngram_size]
        for index in range(len(padded) - ngram_size + 1)
    }


def character_ngram_jaccard(
    left: object,
    right: object,
    *,
    ngram_size: int = CHARACTER_NGRAM_SIZE,
) -> float:
    """Compute exact Jaccard similarity over unique padded character n-grams."""

    left_ngrams = character_ngrams(left, ngram_size=ngram_size)
    right_ngrams = character_ngrams(right, ngram_size=ngram_size)
    if not left_ngrams and not right_ngrams:
        return 0.0
    union = left_ngrams | right_ngrams
    return float(len(left_ngrams & right_ngrams) / len(union))


def _pair_records(rows: tuple[_PlantedText, ...]) -> tuple[_PairRecord, ...]:
    normalized = [normalize_text(row.text) for row in rows]
    token_sets = [set(value.split()) for value in normalized]
    ngrams = [character_ngrams(value) for value in normalized]
    pairs: list[_PairRecord] = []
    for left_index, right_index in combinations(range(len(rows)), 2):
        left = rows[left_index]
        right = rows[right_index]
        union = ngrams[left_index] | ngrams[right_index]
        similarity = (
            len(ngrams[left_index] & ngrams[right_index]) / len(union)
            if union
            else 0.0
        )
        contrast_negative = (
            left.contrast_family == right.truth_family
            or right.contrast_family == left.truth_family
        )
        pairs.append(
            _PairRecord(
                left_index=left_index,
                right_index=right_index,
                true_duplicate=left.truth_family == right.truth_family,
                contrast_negative=contrast_negative,
                hard_negative_kind=(
                    (left.hard_negative_kind or right.hard_negative_kind)
                    if contrast_negative
                    else None
                ),
                normalized_exact=normalized[left_index] == normalized[right_index],
                token_set_equality=token_sets[left_index] == token_sets[right_index],
                similarity=float(similarity),
            )
        )
    return tuple(pairs)


def _safe_rate(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _pair_metrics(
    pairs: Sequence[_PairRecord],
    predicate: Callable[[_PairRecord], bool],
    *,
    truth_labels: Sequence[str] | None = None,
) -> dict[str, object]:
    true_positive = false_positive = false_negative = true_negative = 0
    flagged_contrast_negative_pairs = 0
    for pair in pairs:
        actual = (
            truth_labels[pair.left_index] == truth_labels[pair.right_index]
            if truth_labels is not None
            else pair.true_duplicate
        )
        predicted = bool(predicate(pair))
        if actual and predicted:
            true_positive += 1
        elif actual:
            false_negative += 1
        elif predicted:
            false_positive += 1
            if truth_labels is None:
                flagged_contrast_negative_pairs += int(pair.contrast_negative)
        else:
            true_negative += 1

    precision = _safe_rate(true_positive, true_positive + false_positive)
    recall = _safe_rate(true_positive, true_positive + false_negative)
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = float(2.0 * precision * recall / (precision + recall))
    return {
        "pairs": len(pairs),
        "true_positive_pairs": true_positive,
        "false_positive_pairs": false_positive,
        "false_negative_pairs": false_negative,
        "true_negative_pairs": true_negative,
        "predicted_positive_pairs": true_positive + false_positive,
        "actual_positive_pairs": true_positive + false_negative,
        "actual_negative_pairs": false_positive + true_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": _safe_rate(
            false_positive,
            false_positive + true_negative,
        ),
        "flagged_contrast_negative_pairs": flagged_contrast_negative_pairs,
    }


def _components(
    row_count: int,
    pairs: Sequence[_PairRecord],
    *,
    threshold: float,
) -> tuple[tuple[int, ...], ...]:
    parents = list(range(row_count))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for pair in pairs:
        if pair.similarity >= threshold:
            union(pair.left_index, pair.right_index)

    components: dict[int, list[int]] = {}
    for index in range(row_count):
        components.setdefault(find(index), []).append(index)
    return tuple(sorted(tuple(sorted(members)) for members in components.values()))


def _component_metrics(
    rows: tuple[_PlantedText, ...],
    components: tuple[tuple[int, ...], ...],
    *,
    truth_labels: Sequence[str] | None = None,
) -> dict[str, object]:
    labels = list(truth_labels) if truth_labels is not None else [
        row.truth_family for row in rows
    ]
    duplicate_components = [members for members in components if len(members) > 1]
    impure_components = [
        members
        for members in duplicate_components
        if len({labels[index] for index in members}) > 1
    ]
    clustered_rows = sum(len(members) for members in duplicate_components)
    impure_rows = sum(len(members) for members in impure_components)

    truth_members: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        truth_members.setdefault(label, []).append(index)
    planted_families = {
        family: members for family, members in truth_members.items() if len(members) > 1
    }
    predicted_component_by_row = {
        row_index: component_index
        for component_index, members in enumerate(components)
        for row_index in members
    }
    family_component_counts = {
        family: len({predicted_component_by_row[index] for index in members})
        for family, members in planted_families.items()
    }
    families_not_split = sum(count == 1 for count in family_component_counts.values())
    split_families = len(family_component_counts) - families_not_split
    component_member_sets = [set(members) for members in components]
    exactly_recovered_families = sum(
        any(set(members) == component_members for component_members in component_member_sets)
        for members in planted_families.values()
    )
    split_family_rows = sum(
        len(planted_families[family])
        for family, count in family_component_counts.items()
        if count > 1
    )
    planted_family_rows = sum(len(members) for members in planted_families.values())

    closure_pairs = [
        (left, right)
        for members in duplicate_components
        for left, right in combinations(members, 2)
    ]
    true_positive_pairs = sum(labels[left] == labels[right] for left, right in closure_pairs)
    actual_positive_pairs = sum(
        len(members) * (len(members) - 1) // 2 for members in truth_members.values()
    )
    component_pair_precision = _safe_rate(true_positive_pairs, len(closure_pairs))
    component_pair_recall = _safe_rate(true_positive_pairs, actual_positive_pairs)

    b3_precision_rows: list[float] = []
    b3_recall_rows: list[float] = []
    for members in components:
        for index in members:
            overlap = sum(labels[other] == labels[index] for other in members)
            b3_precision_rows.append(overlap / len(members))
            b3_recall_rows.append(overlap / len(truth_members[labels[index]]))
    b3_precision = fmean(b3_precision_rows)
    b3_recall = fmean(b3_recall_rows)
    b3_f1 = (
        2.0 * b3_precision * b3_recall / (b3_precision + b3_recall)
        if b3_precision + b3_recall
        else 0.0
    )

    maximum_truth_family_size = max(len(members) for members in truth_members.values())
    maximum_component_size = max(len(members) for members in components)
    return {
        "total_components": len(components),
        "duplicate_components": len(duplicate_components),
        "singleton_components": len(components) - len(duplicate_components),
        "clustered_rows": clustered_rows,
        "clustered_row_share": float(clustered_rows / len(rows)),
        "component_pair_precision": component_pair_precision,
        "component_pair_recall": component_pair_recall,
        "component_pair_f1": (
            2.0 * component_pair_precision * component_pair_recall
            / (component_pair_precision + component_pair_recall)
            if component_pair_precision is not None
            and component_pair_recall is not None
            and component_pair_precision + component_pair_recall
            else None
        ),
        "impure_components": len(impure_components),
        "impure_component_share": _safe_rate(
            len(impure_components),
            len(duplicate_components),
        ),
        "rows_in_impure_components": impure_rows,
        "rows_in_impure_component_share": float(impure_rows / len(rows)),
        "max_truth_families_in_one_component": max(
            (len({labels[index] for index in members}) for members in components),
            default=0,
        ),
        "planted_duplicate_families": len(planted_families),
        "families_not_split": families_not_split,
        "families_split_across_components": split_families,
        "family_nonfragmentation_recall": float(
            families_not_split / len(planted_families)
        ),
        "families_exactly_recovered": exactly_recovered_families,
        "exact_family_recovery_share": float(
            exactly_recovered_families / len(planted_families)
        ),
        "rows_in_split_truth_families": split_family_rows,
        "rows_in_split_truth_family_share_all_rows": float(
            split_family_rows / len(rows)
        ),
        "rows_in_split_truth_family_share_planted_family_rows": float(
            split_family_rows / planted_family_rows
        ),
        "max_components_for_one_truth_family": max(family_component_counts.values()),
        "b_cubed_precision": float(b3_precision),
        "b_cubed_recall": float(b3_recall),
        "b_cubed_f1": float(b3_f1),
        "largest_component_size": maximum_component_size,
        "largest_truth_family_size": maximum_truth_family_size,
        "largest_component_to_truth_family_ratio": float(
            maximum_component_size / maximum_truth_family_size
        ),
    }


def _hard_negative_metrics(
    pairs: Sequence[_PairRecord],
    components: Sequence[Sequence[int]],
    *,
    threshold: float,
) -> dict[str, object]:
    contrast_pairs = [pair for pair in pairs if pair.contrast_negative]
    component_by_row = {
        row_index: component_index
        for component_index, members in enumerate(components)
        for row_index in members
    }

    def directly_merged(pair: _PairRecord) -> bool:
        return pair.similarity >= threshold

    def colocated(pair: _PairRecord) -> bool:
        return component_by_row[pair.left_index] == component_by_row[pair.right_index]

    direct_merges = sum(directly_merged(pair) for pair in contrast_pairs)
    component_merges = sum(colocated(pair) for pair in contrast_pairs)
    kinds = sorted({pair.hard_negative_kind for pair in contrast_pairs})
    by_kind = {}
    for kind in kinds:
        stratum = [pair for pair in contrast_pairs if pair.hard_negative_kind == kind]
        direct = sum(directly_merged(pair) for pair in stratum)
        component = sum(colocated(pair) for pair in stratum)
        by_kind[str(kind)] = {
            "pairs": len(stratum),
            "direct_edge_false_merge_pairs": direct,
            "direct_edge_false_merge_rate": float(direct / len(stratum)),
            "component_colocation_false_merge_pairs": component,
            "component_colocation_false_merge_rate": float(component / len(stratum)),
        }
    return {
        "pairs": len(contrast_pairs),
        "direct_edge_false_merge_pairs": direct_merges,
        "direct_edge_false_merge_rate": float(direct_merges / len(contrast_pairs)),
        "component_colocation_false_merge_pairs": component_merges,
        "component_colocation_false_merge_rate": float(
            component_merges / len(contrast_pairs)
        ),
        "by_kind": by_kind,
    }


def _transformation_nonfragmentation(
    rows: tuple[_PlantedText, ...],
    components: tuple[tuple[int, ...], ...],
) -> dict[str, dict[str, object]]:
    component_by_row = {
        row_index: component_index
        for component_index, members in enumerate(components)
        for row_index in members
    }
    family_rows: dict[str, list[int]] = {}
    family_transform: dict[str, str] = {}
    for index, row in enumerate(rows):
        if row.transformation in {"base", "hard_negative", "background_singleton"}:
            continue
        family_rows.setdefault(row.truth_family, []).append(index)
        family_transform[row.truth_family] = row.transformation
    for index, row in enumerate(rows):
        if row.transformation == "base":
            family_rows.setdefault(row.truth_family, []).append(index)

    output: dict[str, dict[str, object]] = {}
    for transformation in _TRANSFORMATIONS:
        families = [
            family
            for family, observed_transformation in family_transform.items()
            if observed_transformation == transformation
        ]
        not_split = sum(
            len({component_by_row[index] for index in family_rows[family]}) == 1
            for family in families
        )
        output[transformation] = {
            "families": len(families),
            "families_not_split": not_split,
            "family_nonfragmentation_recall": float(not_split / len(families)),
        }
    return output


def _threshold_result(
    rows: tuple[_PlantedText, ...],
    pairs: tuple[_PairRecord, ...],
    threshold: float,
) -> dict[str, object]:
    components = _components(len(rows), pairs, threshold=threshold)
    return {
        "threshold": threshold,
        "direct_pair_metrics": _pair_metrics(
            pairs,
            lambda pair: pair.similarity >= threshold,
        ),
        "component_metrics": _component_metrics(rows, components),
        "hard_negative_diagnostics": _hard_negative_metrics(
            pairs,
            components,
            threshold=threshold,
        ),
        "transformation_nonfragmentation": _transformation_nonfragmentation(
            rows,
            components,
        ),
    }


def _fixture_hash(rows: tuple[_PlantedText, ...]) -> str:
    payload = "\n".join(
        "|".join(
            (
                row.truth_family,
                row.transformation,
                row.contrast_family or "",
                row.hard_negative_kind or "",
                row.text,
            )
        )
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _run_seed(seed: int) -> _SeedRun:
    rows = _generate_planted_fixture(seed)
    pairs = _pair_records(rows)
    true_pairs = [pair for pair in pairs if pair.true_duplicate]
    contrast_pairs = [pair for pair in pairs if pair.contrast_negative]
    normalized_collisions = sum(pair.normalized_exact for pair in pairs)
    token_set_collisions = sum(pair.token_set_equality for pair in pairs)
    transformation_counts = {
        transformation: sum(row.transformation == transformation for row in rows)
        for transformation in _TRANSFORMATIONS
    }
    contract_checks = {
        "row_count_exact": len(rows) == ROWS_PER_SEED,
        "all_pair_count_exact": len(pairs) == ROWS_PER_SEED * (ROWS_PER_SEED - 1) // 2,
        "fuzzy_positive_pair_count_exact": (
            len(true_pairs) == FUZZY_POSITIVE_PAIRS_PER_SEED
        ),
        "contrast_negative_pair_count_exact": (
            len(contrast_pairs) == CONTRAST_NEGATIVE_PAIRS_PER_SEED
        ),
        "all_positive_pairs_differ_under_normalized_exact": all(
            not pair.normalized_exact for pair in true_pairs
        ),
        "all_positive_pairs_differ_under_token_set_equality": all(
            not pair.token_set_equality for pair in true_pairs
        ),
        "no_cross_family_normalized_exact_collision": normalized_collisions == 0,
        "no_cross_family_token_set_collision": token_set_collisions == 0,
        "transformation_counts_balanced": (
            set(transformation_counts.values())
            == {FAMILIES_PER_SEED // len(_TRANSFORMATIONS)}
        ),
    }
    if not all(contract_checks.values()):
        failed = [name for name, value in contract_checks.items() if not value]
        raise RuntimeError(f"Planted fuzzy fixture contract failed for seed {seed}: {failed}")

    equality_baselines = {
        "normalized_exact": _pair_metrics(
            pairs,
            lambda pair: pair.normalized_exact,
        ),
        "token_set_equality": _pair_metrics(
            pairs,
            lambda pair: pair.token_set_equality,
        ),
    }
    return _SeedRun(
        seed=seed,
        rows=rows,
        pairs=pairs,
        threshold_results=tuple(
            _threshold_result(rows, pairs, threshold)
            for threshold in JACCARD_THRESHOLD_GRID
        ),
        equality_baselines=equality_baselines,
        fixture_hash=_fixture_hash(rows),
        contract_checks=contract_checks,
    )


def _result_at_threshold(run: _SeedRun, threshold: float) -> dict[str, object]:
    return next(
        result for result in run.threshold_results if result["threshold"] == threshold
    )


def _aggregate(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("Cannot aggregate an empty value sequence")
    return {
        "runs": len(values),
        "mean": float(fmean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _required_float(value: object, *, name: str) -> float:
    if not isinstance(value, int | float) or not math.isfinite(float(value)):
        raise RuntimeError(f"Required fuzzy benchmark metric is not finite: {name}")
    return float(value)


def _aggregate_threshold_runs(
    runs: Sequence[_SeedRun],
    *,
    threshold: float,
) -> dict[str, object]:
    results = [_result_at_threshold(run, threshold) for run in runs]
    direct_names = (
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "false_positive_pairs",
        "false_negative_pairs",
        "flagged_contrast_negative_pairs",
    )
    component_names = (
        "component_pair_precision",
        "component_pair_recall",
        "component_pair_f1",
        "impure_component_share",
        "rows_in_impure_component_share",
        "family_nonfragmentation_recall",
        "exact_family_recovery_share",
        "rows_in_split_truth_family_share_all_rows",
        "rows_in_split_truth_family_share_planted_family_rows",
        "b_cubed_precision",
        "b_cubed_recall",
        "b_cubed_f1",
        "largest_component_to_truth_family_ratio",
    )
    return {
        "threshold": threshold,
        "seeds": len(runs),
        "direct_pair_metrics": {
            name: _aggregate(
                [
                    _required_float(
                        result["direct_pair_metrics"][name],
                        name=f"direct.{name}",
                    )
                    for result in results
                ]
            )
            for name in direct_names
        },
        "component_metrics": {
            name: _aggregate(
                [
                    _required_float(
                        result["component_metrics"][name],
                        name=f"component.{name}",
                    )
                    for result in results
                ]
            )
            for name in component_names
        },
        "hard_negative_diagnostics": {
            metric: _aggregate(
                [
                    float(result["hard_negative_diagnostics"][metric])
                    for result in results
                ]
            )
            for metric in (
                "direct_edge_false_merge_rate",
                "component_colocation_false_merge_rate",
            )
        },
        "transformation_nonfragmentation": {
            transformation: _aggregate(
                [
                    float(
                        result["transformation_nonfragmentation"][transformation][
                            "family_nonfragmentation_recall"
                        ]
                    )
                    for result in results
                ]
            )
            for transformation in _TRANSFORMATIONS
        },
    }


def _select_threshold(development_runs: Sequence[_SeedRun]) -> dict[str, object]:
    candidates = [
        _aggregate_threshold_runs(development_runs, threshold=threshold)
        for threshold in JACCARD_THRESHOLD_GRID
    ]
    admissible = [
        candidate
        for candidate in candidates
        if candidate["component_metrics"]["component_pair_precision"]["min"]
        >= THRESHOLD_SELECTION_MIN_COMPONENT_PRECISION
    ]
    selected = None
    if admissible:
        selected = max(
            admissible,
            key=lambda candidate: (
                candidate["component_metrics"]["component_pair_recall"]["mean"],
                candidate["threshold"],
            ),
        )["threshold"]
    return {
        "development_seeds": len(development_runs),
        "selection_rule": (
            "Among grid values whose minimum development-seed component-pair precision is "
            f"at least {THRESHOLD_SELECTION_MIN_COMPONENT_PRECISION:.2f}, choose the highest "
            "mean component-pair recall; break ties toward the higher threshold."
        ),
        "selected_threshold": selected,
        "no_admissible_threshold": selected is None,
        "evaluation_truth_or_metrics_used": False,
        "candidates": candidates,
    }


def _quantile(values: Sequence[float], probability: float) -> float:
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between zero and one")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def _seed_bootstrap_sensitivity(
    evaluation_runs: Sequence[_SeedRun],
    *,
    threshold: float,
    draws: int,
) -> dict[str, object]:
    if draws <= 0:
        raise ValueError("draws must be positive")
    metric_names = ("component_pair_precision", "component_pair_recall")
    values = {
        name: [
            _required_float(
                _result_at_threshold(run, threshold)["component_metrics"][name],
                name=name,
            )
            for run in evaluation_runs
        ]
        for name in metric_names
    }
    randomizer = random.Random(2026101601)
    common_indices = [
        [randomizer.randrange(len(evaluation_runs)) for _ in evaluation_runs]
        for _ in range(draws)
    ]
    bootstrap_means = {
        name: [fmean(values[name][index] for index in indices) for indices in common_indices]
        for name in metric_names
    }
    lower_probability = 0.025
    upper_probability = 0.975
    points = {
        name: {
            "estimate": float(fmean(values[name])),
            "lower": _quantile(bootstrap_means[name], lower_probability),
            "upper": _quantile(bootstrap_means[name], upper_probability),
        }
        for name in metric_names
    }
    return {
        "unit": "authored generator seed",
        "seed_runs": len(evaluation_runs),
        "common_resamples": True,
        "draws": draws,
        "reference_threshold": threshold,
        "metrics": list(metric_names),
        "method": "descriptive percentile seed-resampling sensitivity band",
        "interval_mass": 0.95,
        "lower_quantile": lower_probability,
        "upper_quantile": upper_probability,
        "quantile_interpolation": "linear",
        "confidence_interval_claim": False,
        "finite_sample_coverage_guarantee": False,
        "points": points,
        "interpretation": (
            "A descriptive sensitivity band over eight authored generator seeds, not a "
            "confidence interval. Ten thousand resamples reduce Monte Carlo noise but do "
            "not create additional independent evidence or cover real language, generator "
            "misspecification, future drift, or threshold retraining."
        ),
    }


def _component_pair_metrics_for_labels(
    components: Sequence[Sequence[int]],
    labels: Sequence[str],
) -> tuple[float, float]:
    predicted_pairs = sum(len(members) * (len(members) - 1) // 2 for members in components)
    label_counts = Counter(labels)
    actual_pairs = sum(count * (count - 1) // 2 for count in label_counts.values())
    true_positive_pairs = 0
    for members in components:
        within_component = Counter(labels[index] for index in members)
        true_positive_pairs += sum(
            count * (count - 1) // 2 for count in within_component.values()
        )
    precision = _safe_rate(true_positive_pairs, predicted_pairs)
    recall = _safe_rate(true_positive_pairs, actual_pairs)
    return (
        _required_float(precision, name="null.component_pair_precision"),
        _required_float(recall, name="null.component_pair_recall"),
    )


def _sampled_pair_precision_recall(
    pairs: Sequence[_PairRecord],
    sampled_indices: Sequence[int],
    *,
    actual_positive_pairs: int,
) -> tuple[float, float]:
    if not sampled_indices:
        raise ValueError("sampled_indices must not be empty")
    if actual_positive_pairs <= 0:
        raise ValueError("actual_positive_pairs must be positive")
    sampled_true_positives = sum(pairs[index].true_duplicate for index in sampled_indices)
    return (
        float(sampled_true_positives / len(sampled_indices)),
        float(sampled_true_positives / actual_positive_pairs),
    )


def _null_controls(
    evaluation_runs: Sequence[_SeedRun],
    *,
    threshold: float,
) -> dict[str, object]:
    permuted_precision: list[float] = []
    permuted_recall: list[float] = []
    random_precision: list[float] = []
    random_recall: list[float] = []

    run_inputs = [
        {
            "run": run,
            "components": _components(len(run.rows), run.pairs, threshold=threshold),
            "labels": [row.truth_family for row in run.rows],
            "observed_edge_count": sum(
                pair.similarity >= threshold for pair in run.pairs
            ),
        }
        for run in evaluation_runs
    ]

    for draw in range(NULL_CONTROL_DRAWS):
        draw_permuted_precision: list[float] = []
        draw_permuted_recall: list[float] = []
        draw_random_precision: list[float] = []
        draw_random_recall: list[float] = []
        for run_input in run_inputs:
            run = run_input["run"]
            labels = run_input["labels"]
            shuffled = labels.copy()
            seed_value = int.from_bytes(_stable_digest("permute", run.seed, draw)[:8], "big")
            random.Random(seed_value).shuffle(shuffled)
            component_precision, component_recall = _component_pair_metrics_for_labels(
                run_input["components"],
                shuffled,
            )
            draw_permuted_precision.append(component_precision)
            draw_permuted_recall.append(component_recall)

            seed_value = int.from_bytes(
                _stable_digest("random-edges", run.seed, draw)[:8],
                "big",
            )
            sampled_indices = random.Random(seed_value).sample(
                range(len(run.pairs)),
                run_input["observed_edge_count"],
            )
            sampled_precision, sampled_recall = _sampled_pair_precision_recall(
                run.pairs,
                sampled_indices,
                actual_positive_pairs=FUZZY_POSITIVE_PAIRS_PER_SEED,
            )
            draw_random_precision.append(sampled_precision)
            draw_random_recall.append(sampled_recall)

        permuted_precision.append(float(fmean(draw_permuted_precision)))
        permuted_recall.append(float(fmean(draw_permuted_recall)))
        random_precision.append(float(fmean(draw_random_precision)))
        random_recall.append(float(fmean(draw_random_recall)))

    observed = _aggregate_threshold_runs(evaluation_runs, threshold=threshold)
    observed_component_precision = float(
        observed["component_metrics"]["component_pair_precision"]["mean"]
    )
    observed_component_recall = float(
        observed["component_metrics"]["component_pair_recall"]["mean"]
    )
    permutation_summary = {
        "draws": len(permuted_precision),
        "reference_threshold": threshold,
        "draw_statistic": "equal-weight mean across all evaluation seeds",
        "envelope_quantile": 0.99,
        "component_pair_precision": {
            **_aggregate(permuted_precision),
            "p99": _quantile(permuted_precision, 0.99),
        },
        "component_pair_recall": {
            **_aggregate(permuted_recall),
            "p99": _quantile(permuted_recall, 0.99),
        },
    }
    random_summary = {
        "draws": len(random_precision),
        "reference_threshold": threshold,
        "draw_statistic": "equal-weight mean across all evaluation seeds",
        "envelope_quantile": 0.99,
        "scope": "direct pairs only; edge count matched within each seed",
        "direct_pair_precision": {
            **_aggregate(random_precision),
            "p99": _quantile(random_precision, 0.99),
        },
        "direct_pair_recall": {
            **_aggregate(random_recall),
            "p99": _quantile(random_recall, 0.99),
        },
    }
    return {
        "truth_label_permutation": permutation_summary,
        "matched_edge_count_random_pairs": random_summary,
        "gate": {
            "observed_component_precision_exceeds_permutation_p99": (
                observed_component_precision
                > permutation_summary["component_pair_precision"]["p99"]
            ),
            "observed_component_recall_exceeds_permutation_p99": (
                observed_component_recall
                > permutation_summary["component_pair_recall"]["p99"]
            ),
            "observed_direct_precision_exceeds_random_p99": (
                observed["direct_pair_metrics"]["precision"]["mean"]
                > random_summary["direct_pair_precision"]["p99"]
            ),
            "observed_direct_recall_exceeds_random_p99": (
                observed["direct_pair_metrics"]["recall"]["mean"]
                > random_summary["direct_pair_recall"]["p99"]
            ),
        },
        "interpretation": (
            "Fixed benchmark-level diagnostic null envelopes, not p-values or calibrated "
            "hypothesis tests. Each draw is aggregated across the same evaluation seeds as "
            "the observed statistic. The random-pair control matches only direct edge count, "
            "not degree distribution or component topology."
        ),
    }


def _aggregate_equality_baselines(runs: Sequence[_SeedRun]) -> dict[str, object]:
    return {
        method: {
            metric: _aggregate(
                [
                    _required_float(
                        run.equality_baselines[method][metric],
                        name=f"{method}.{metric}",
                    )
                    for run in runs
                ]
            )
            for metric in (
                "predicted_positive_pairs",
                "true_positive_pairs",
                "false_positive_pairs",
                "recall",
            )
        }
        for method in ("normalized_exact", "token_set_equality")
    }


def _artifact_release_gate(
    report: dict[str, object],
    *,
    development_runs: Sequence[_SeedRun],
    evaluation_runs: Sequence[_SeedRun],
    enforced: bool,
) -> dict[str, object]:
    all_runs = [*development_runs, *evaluation_runs]
    order_check_run = evaluation_runs[0]
    reversed_rows = tuple(reversed(order_check_run.rows))
    reversed_pairs = _pair_records(reversed_rows)
    observed = _result_at_threshold(order_check_run, PRIMARY_JACCARD_THRESHOLD)
    reversed_result = _threshold_result(
        reversed_rows,
        reversed_pairs,
        PRIMARY_JACCARD_THRESHOLD,
    )
    order_invariant = (
        observed["direct_pair_metrics"] == reversed_result["direct_pair_metrics"]
        and observed["component_metrics"] == reversed_result["component_metrics"]
        and observed["hard_negative_diagnostics"]
        == reversed_result["hard_negative_diagnostics"]
        and observed["transformation_nonfragmentation"]
        == reversed_result["transformation_nonfragmentation"]
    )
    null_gate = report["negative_controls"]["gate"]
    equality = report["equality_baselines"]
    uncertainty = report["seed_bootstrap_sensitivity"]
    try:
        assert_aggregate_report_safe(report)
    except ValueError:
        public_safety_scan_passed = False
    else:
        public_safety_scan_passed = True
    uncertainty_points = uncertainty["points"].values()
    null_sections = (
        report["negative_controls"]["truth_label_permutation"],
        report["negative_controls"]["matched_edge_count_random_pairs"],
    )
    checks = {
        "development_and_evaluation_seeds_are_disjoint": not (
            set(DEVELOPMENT_SEEDS) & set(EVALUATION_SEEDS)
        ),
        "seed_lists_match_contract": (
            [run.seed for run in development_runs] == list(DEVELOPMENT_SEEDS)
            and [run.seed for run in evaluation_runs] == list(EVALUATION_SEEDS)
            and report["fixture_contract"]["development_seeds"]
            == list(DEVELOPMENT_SEEDS)
            and report["fixture_contract"]["evaluation_seeds"]
            == list(EVALUATION_SEEDS)
        ),
        "all_fixture_contract_checks_pass": all(
            all(run.contract_checks.values()) for run in all_runs
        ),
        "all_fixture_hashes_are_present_and_unique": (
            len({run.fixture_hash for run in all_runs}) == len(all_runs)
        ),
        "threshold_grid_complete_for_every_seed": all(
            [result["threshold"] for result in run.threshold_results]
            == list(JACCARD_THRESHOLD_GRID)
            for run in all_runs
        ),
        "threshold_selection_uses_development_only": (
            report["threshold_selection"]["evaluation_truth_or_metrics_used"] is False
        ),
        "equality_baselines_have_zero_fuzzy_recall": all(
            equality[method]["recall"]["max"] == 0.0
            and equality[method]["predicted_positive_pairs"]["max"] == 0.0
            for method in equality
        ),
        "negative_controls_fall_below_observed_diagnostics": all(null_gate.values()),
        "negative_controls_use_benchmark_level_draws": all(
            section["draws"] == NULL_CONTROL_DRAWS
            and section["draw_statistic"]
            == "equal-weight mean across all evaluation seeds"
            and section["reference_threshold"] == PRIMARY_JACCARD_THRESHOLD
            for section in null_sections
        ),
        "input_order_does_not_change_aggregate_diagnostics": order_invariant,
        "bootstrap_contract_complete": (
            uncertainty["draws"] == SEED_BOOTSTRAP_DRAWS
            and uncertainty["seed_runs"] == len(EVALUATION_SEEDS)
            and uncertainty["common_resamples"] is True
            and uncertainty["reference_threshold"] == PRIMARY_JACCARD_THRESHOLD
            and uncertainty["confidence_interval_claim"] is False
            and uncertainty["finite_sample_coverage_guarantee"] is False
            and uncertainty["quantile_interpolation"] == "linear"
            and all(
                math.isfinite(point["lower"])
                and math.isfinite(point["estimate"])
                and math.isfinite(point["upper"])
                and point["lower"] <= point["estimate"] <= point["upper"]
                for point in uncertainty_points
            )
        ),
        "aggregate_only_metadata_flags_are_consistent": (
            report["synthetic_data"] is True
            and report["source_rows_included"] is False
            and report["source_trained_artifacts_included"] is False
            and report["row_level_details_included"] is False
        ),
        "public_safety_scan_passed": public_safety_scan_passed,
    }
    passed = all(checks.values())
    if enforced and not passed:
        failed = [name for name, value in checks.items() if not value]
        raise RuntimeError(f"Fuzzy-reference artifact release gate failed: {failed}")
    return {
        "enforced": enforced,
        "passed": passed if enforced else None,
        "checks": checks,
    }


def _synthetic_adoption_gate(
    report: dict[str, object],
    evaluation_runs: Sequence[_SeedRun],
) -> dict[str, object]:
    selected = report["threshold_selection"]["selected_threshold"]
    checks = {
        "development_selection_found_admissible_threshold": selected is not None,
        "evaluation_component_precision_min_at_least_0_95": False,
        "evaluation_component_recall_mean_at_least_0_80": False,
        "evaluation_exact_family_recovery_mean_at_least_0_80": False,
        "every_transformation_nonfragmentation_min_at_least_0_60": False,
        "every_hard_negative_kind_component_colocation_max_at_most_0_02": False,
        "largest_component_no_more_than_twice_largest_truth_family": False,
    }
    if selected is not None:
        evaluation = _aggregate_threshold_runs(evaluation_runs, threshold=float(selected))
        checks.update(
            {
                "evaluation_component_precision_min_at_least_0_95": (
                    evaluation["component_metrics"]["component_pair_precision"]["min"]
                    >= 0.95
                ),
                "evaluation_component_recall_mean_at_least_0_80": (
                    evaluation["component_metrics"]["component_pair_recall"]["mean"]
                    >= SYNTHETIC_ADOPTION_MIN_COMPONENT_RECALL
                ),
                "evaluation_exact_family_recovery_mean_at_least_0_80": (
                    evaluation["component_metrics"]["exact_family_recovery_share"][
                        "mean"
                    ]
                    >= 0.80
                ),
                "every_transformation_nonfragmentation_min_at_least_0_60": all(
                    summary["min"] >= 0.60
                    for summary in evaluation["transformation_nonfragmentation"].values()
                ),
                "every_hard_negative_kind_component_colocation_max_at_most_0_02": all(
                    max(
                        _result_at_threshold(run, float(selected))["hard_negative_diagnostics"]
                        ["by_kind"][kind]["component_colocation_false_merge_rate"]
                        for run in evaluation_runs
                    )
                    <= 0.02
                    for kind in {issue[0] for issue in _ISSUES}
                ),
                "largest_component_no_more_than_twice_largest_truth_family": (
                    evaluation["component_metrics"]
                    ["largest_component_to_truth_family_ratio"]["max"]
                    <= 2.0
                ),
            }
        )
    passed = all(checks.values())
    return {
        "passed": passed,
        "checks": checks,
        "status": (
            "synthetic_gate_passed_not_operationally_validated"
            if passed
            else "diagnostic_only_not_eligible_for_split_replacement"
        ),
        "model_split_replaced": False,
        "real_world_validation": False,
    }


def fuzzy_duplicate_reference_benchmark(
    *,
    enforce_release_gate: bool,
    bootstrap_draws: int = SEED_BOOTSTRAP_DRAWS,
) -> dict[str, object]:
    """Run a synthetic-only multi-seed exhaustive fuzzy-reference benchmark."""

    development_runs = [_run_seed(seed) for seed in DEVELOPMENT_SEEDS]
    evaluation_runs = [_run_seed(seed) for seed in EVALUATION_SEEDS]
    threshold_selection = _select_threshold(development_runs)
    primary_evaluation = _aggregate_threshold_runs(
        evaluation_runs,
        threshold=PRIMARY_JACCARD_THRESHOLD,
    )
    report: dict[str, object] = {
        "artifact_contract_version": "1.0",
        "artifact_scope": "aggregate_only_authored_synthetic_fuzzy_reference",
        "synthetic_data": True,
        "source_rows_included": False,
        "source_trained_artifacts_included": False,
        "row_level_details_included": False,
        "fixture_contract": {
            "rows_per_seed": ROWS_PER_SEED,
            "planted_duplicate_families_per_seed": FAMILIES_PER_SEED,
            "fuzzy_positive_pairs_per_seed": FUZZY_POSITIVE_PAIRS_PER_SEED,
            "contrast_negative_pairs_per_seed": CONTRAST_NEGATIVE_PAIRS_PER_SEED,
            "background_singletons_per_seed": BACKGROUND_ROWS_PER_SEED,
            "development_seed_count": len(DEVELOPMENT_SEEDS),
            "evaluation_seed_count": len(EVALUATION_SEEDS),
            "development_seeds": list(DEVELOPMENT_SEEDS),
            "evaluation_seeds": list(EVALUATION_SEEDS),
            "fixture_hashes_sha256": [
                run.fixture_hash for run in [*development_runs, *evaluation_runs]
            ],
            "truth_source": (
                "Authored generation lineage fixed before text rendering; lineage denotes a "
                "shared generator case, not human semantic equivalence."
            ),
            "all_positive_pairs_required_to_be_fuzzy_only": True,
        },
        "detector_contract": {
            "normalizer": "lowercase alphanumeric whitespace normalization",
            "representation": "set of unique padded character trigrams",
            "similarity": "exact Jaccard",
            "character_ngram_size": CHARACTER_NGRAM_SIZE,
            "pair_universe": "every unordered pair within each seed fixture",
            "approximate_candidate_index_used": False,
            "top_k_limit": None,
            "fixed_illustrative_reference_threshold": PRIMARY_JACCARD_THRESHOLD,
            "reference_threshold_role": (
                "fixed illustrative diagnostic point; not selected, preregistered, or "
                "admissible"
            ),
            "threshold_grid": list(JACCARD_THRESHOLD_GRID),
            "semantic_similarity_claim": False,
            "evaluation_case_status": (
                "fixed authored benchmark cases reviewed during method development; not an "
                "untouched holdout"
            ),
        },
        "threshold_selection": threshold_selection,
        "equality_baselines": _aggregate_equality_baselines(evaluation_runs),
        "fixed_illustrative_reference_evaluation": primary_evaluation,
        "threshold_sensitivity": [
            _aggregate_threshold_runs(evaluation_runs, threshold=threshold)
            for threshold in JACCARD_THRESHOLD_GRID
        ],
        "seed_bootstrap_sensitivity": _seed_bootstrap_sensitivity(
            evaluation_runs,
            threshold=PRIMARY_JACCARD_THRESHOLD,
            draws=bootstrap_draws,
        ),
        "negative_controls": _null_controls(
            evaluation_runs,
            threshold=PRIMARY_JACCARD_THRESHOLD,
        ),
        "interpretation": {
            "diagnostic_only": True,
            "false_merge": (
                "A direct edge or connected component joins different planted lineages."
            ),
            "component_impurity": (
                "Transitive closure can amplify one bad edge, so component risk is reported "
                "beside direct-pair metrics."
            ),
            "false_split": (
                "A planted lineage occupies more than one predicted connected component. "
                "The report separates all-row exposure from exposure among planted-family "
                "rows."
            ),
            "family_metric_naming": (
                "Nonfragmentation means all members share a component even if that component "
                "is impure; exact recovery additionally requires no extra members."
            ),
            "generalization": (
                "Results describe authored generator variation only; they are not semantic-"
                "duplicate accuracy, a scalable MinHash/LSH result, or a deployment threshold."
            ),
            "existing_model_evaluation_unchanged": True,
            "existing_fingerprint_split_fuzzy_isolation_claim": False,
        },
        "limitations": [
            "No Amazon or other source review row, metric, embedding, or trained artifact is used.",
            (
                "Planted lineage is generator provenance, not a human judgment of semantic "
                "equivalence, plagiarism, fraud, authorship, or moderation need."
            ),
            (
                "The exhaustive all-pairs reference is quadratic and intentionally small; it "
                "does not demonstrate scalable candidate generation."
            ),
            (
                "The threshold grid and error rates are conditional on authored vocabulary, "
                "transformations, hard negatives, and generator seeds."
            ),
            (
                "The reported benchmark seeds have been inspected during method development; "
                "any future confirmatory adoption claim requires newly frozen, untouched "
                "generator seeds after the method and gates are fixed."
            ),
            (
                "Seed-bootstrap bands are descriptive sensitivity summaries, not confidence "
                "intervals, and do not cover real language, future drift, generator "
                "misspecification, or threshold retraining."
            ),
            (
                "The benchmark does not modify or prove fuzzy isolation of the model's current "
                "token-set-equality fingerprint split."
            ),
            "No causal, operational, staffing, safety, or business-value claim is supported.",
        ],
    }
    report["synthetic_adoption_gate"] = _synthetic_adoption_gate(
        report,
        evaluation_runs,
    )
    report["artifact_release_gate"] = _artifact_release_gate(
        report,
        development_runs=development_runs,
        evaluation_runs=evaluation_runs,
        enforced=enforce_release_gate,
    )
    return report
