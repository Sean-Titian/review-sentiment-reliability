from __future__ import annotations

import json
from pathlib import Path

import pytest

from review_reliability.cli import main
from review_reliability.near_duplicates import (
    DEVELOPMENT_SEEDS,
    EVALUATION_SEEDS,
    JACCARD_THRESHOLD_GRID,
    NULL_CONTROL_DRAWS,
    PRIMARY_JACCARD_THRESHOLD,
    ROWS_PER_SEED,
    _component_metrics,
    _components,
    _fixture_hash,
    _generate_planted_fixture,
    _hard_negative_metrics,
    _pair_records,
    _PairRecord,
    _PlantedText,
    _run_seed,
    _sampled_pair_precision_recall,
    _threshold_result,
    character_ngram_jaccard,
    character_ngrams,
    fuzzy_duplicate_reference_benchmark,
)
from review_reliability.public_safety import assert_aggregate_report_safe


@pytest.fixture(scope="module")
def canonical_report() -> dict[str, object]:
    return fuzzy_duplicate_reference_benchmark(enforce_release_gate=True)


def test_character_ngram_jaccard_has_hand_checked_boundary_padding() -> None:
    assert character_ngrams("ab", ngram_size=2) == {" a", "ab", "b "}
    assert character_ngram_jaccard("ab", "ac", ngram_size=2) == pytest.approx(0.2)
    assert character_ngram_jaccard("Same!", "same", ngram_size=3) == 1.0
    assert character_ngram_jaccard("", "", ngram_size=3) == 0.0
    assert character_ngram_jaccard("", "content", ngram_size=3) == 0.0
    with pytest.raises(ValueError, match="positive"):
        character_ngrams("text", ngram_size=0)


def test_seed_fixture_is_deterministic_fuzzy_only_and_count_conserving() -> None:
    first = _run_seed(EVALUATION_SEEDS[0])
    second = _run_seed(EVALUATION_SEEDS[0])
    other = _run_seed(EVALUATION_SEEDS[1])

    assert len(first.rows) == ROWS_PER_SEED == 300
    assert len(first.pairs) == ROWS_PER_SEED * (ROWS_PER_SEED - 1) // 2
    assert all(first.contract_checks.values())
    assert first.fixture_hash == second.fixture_hash
    assert first.fixture_hash != other.fixture_hash
    assert first.rows == second.rows
    assert first.pairs == second.pairs
    for baseline in first.equality_baselines.values():
        assert baseline["predicted_positive_pairs"] == 0
        assert baseline["precision"] is None
        assert baseline["recall"] == 0.0


def test_threshold_grid_reports_nonperfect_pair_and_component_behavior() -> None:
    run = _run_seed(EVALUATION_SEEDS[0])
    assert [result["threshold"] for result in run.threshold_results] == list(
        JACCARD_THRESHOLD_GRID
    )
    primary = next(
        result
        for result in run.threshold_results
        if result["threshold"] == PRIMARY_JACCARD_THRESHOLD
    )
    direct = primary["direct_pair_metrics"]
    component = primary["component_metrics"]
    hard_negative = primary["hard_negative_diagnostics"]

    assert direct["true_positive_pairs"] == 34
    assert direct["false_positive_pairs"] == 1079
    assert direct["false_negative_pairs"] == 26
    assert direct["flagged_contrast_negative_pairs"] == 82
    assert direct["precision"] == pytest.approx(34 / 1113)
    assert direct["recall"] == pytest.approx(34 / 60)
    assert component["component_pair_precision"] < direct["precision"]
    assert component["impure_component_share"] == 1.0
    assert component["rows_in_impure_component_share"] > 0.90
    assert component["exact_family_recovery_share"] == 0.0
    assert (
        component["rows_in_split_truth_family_share_planted_family_rows"]
        > component["rows_in_split_truth_family_share_all_rows"]
    )
    assert component["largest_component_to_truth_family_ratio"] > 50.0
    assert hard_negative["direct_edge_false_merge_pairs"] == 82
    assert (
        hard_negative["component_colocation_false_merge_rate"]
        > hard_negative["direct_edge_false_merge_rate"]
    )


def test_component_metric_detects_transitive_false_bridge() -> None:
    rows = (
        _PlantedText("alpha first", "family_a", "base"),
        _PlantedText("alpha second", "family_a", "phrase_substitution"),
        _PlantedText("different case", "family_b", "background_singleton"),
    )
    metrics = _component_metrics(rows, ((0, 1, 2),))
    assert metrics["component_pair_precision"] == pytest.approx(1 / 3)
    assert metrics["component_pair_recall"] == 1.0
    assert metrics["impure_components"] == 1
    assert metrics["rows_in_impure_components"] == 3
    assert metrics["max_truth_families_in_one_component"] == 2
    assert metrics["family_nonfragmentation_recall"] == 1.0
    assert metrics["exact_family_recovery_share"] == 0.0

    fragmented = _component_metrics(rows, ((0,), (1,), (2,)))
    assert fragmented["rows_in_split_truth_families"] == 2
    assert fragmented["rows_in_split_truth_family_share_all_rows"] == pytest.approx(
        2 / 3
    )
    assert (
        fragmented["rows_in_split_truth_family_share_planted_family_rows"] == 1.0
    )


def test_hard_negative_component_metric_catches_transitive_bridge() -> None:
    pairs = (
        _PairRecord(0, 1, True, False, None, False, False, 0.90),
        _PairRecord(0, 2, False, True, "bridge_case", False, False, 0.10),
        _PairRecord(1, 2, False, False, None, False, False, 0.90),
    )
    components = _components(3, pairs, threshold=0.50)
    metrics = _hard_negative_metrics(pairs, components, threshold=0.50)
    assert components == ((0, 1, 2),)
    assert metrics["direct_edge_false_merge_pairs"] == 0
    assert metrics["component_colocation_false_merge_pairs"] == 1
    assert metrics["by_kind"]["bridge_case"][
        "component_colocation_false_merge_rate"
    ] == 1.0


def test_matched_random_pair_rate_uses_full_truth_denominator() -> None:
    pairs = (
        _PairRecord(0, 1, True, False, None, False, False, 0.0),
        _PairRecord(0, 2, False, False, None, False, False, 0.0),
        _PairRecord(0, 3, True, False, None, False, False, 0.0),
        _PairRecord(1, 2, False, False, None, False, False, 0.0),
    )
    precision, recall = _sampled_pair_precision_recall(
        pairs,
        (0, 1),
        actual_positive_pairs=2,
    )
    assert precision == 0.5
    assert recall == 0.5


def test_seed_metrics_are_invariant_to_fixture_row_order() -> None:
    rows = _generate_planted_fixture(EVALUATION_SEEDS[0])
    forward_pairs = _pair_records(rows)
    reversed_rows = tuple(reversed(rows))
    reversed_pairs = _pair_records(reversed_rows)
    forward = _threshold_result(rows, forward_pairs, PRIMARY_JACCARD_THRESHOLD)
    reverse = _threshold_result(
        reversed_rows,
        reversed_pairs,
        PRIMARY_JACCARD_THRESHOLD,
    )
    assert forward == reverse


def test_development_selection_is_separate_and_honestly_fails_adoption(
    canonical_report: dict[str, object],
) -> None:
    selection = canonical_report["threshold_selection"]
    adoption = canonical_report["synthetic_adoption_gate"]
    assert not set(DEVELOPMENT_SEEDS) & set(EVALUATION_SEEDS)
    assert selection["evaluation_truth_or_metrics_used"] is False
    assert selection["selected_threshold"] is None
    assert selection["no_admissible_threshold"] is True
    assert adoption["passed"] is False
    assert adoption["status"] == "diagnostic_only_not_eligible_for_split_replacement"
    assert adoption["model_split_replaced"] is False
    assert adoption["real_world_validation"] is False


def test_negative_controls_fall_below_observed_and_uncertainty_is_seed_level(
    canonical_report: dict[str, object],
) -> None:
    controls = canonical_report["negative_controls"]
    assert all(controls["gate"].values())
    for section_name in (
        "truth_label_permutation",
        "matched_edge_count_random_pairs",
    ):
        section = controls[section_name]
        assert section["draws"] == NULL_CONTROL_DRAWS
        assert section["reference_threshold"] == PRIMARY_JACCARD_THRESHOLD
        assert section["draw_statistic"] == (
            "equal-weight mean across all evaluation seeds"
        )
    uncertainty = canonical_report["seed_bootstrap_sensitivity"]
    assert uncertainty["unit"] == "authored generator seed"
    assert uncertainty["seed_runs"] == len(EVALUATION_SEEDS)
    assert uncertainty["draws"] == 10_000
    assert uncertainty["common_resamples"] is True
    assert uncertainty["reference_threshold"] == PRIMARY_JACCARD_THRESHOLD
    assert uncertainty["confidence_interval_claim"] is False
    assert uncertainty["finite_sample_coverage_guarantee"] is False
    assert uncertainty["quantile_interpolation"] == "linear"
    for point in uncertainty["points"].values():
        assert point["lower"] <= point["estimate"] <= point["upper"]


def test_report_is_deterministic_aggregate_only_and_public_safe(
    canonical_report: dict[str, object],
) -> None:
    serialized = json.dumps(canonical_report, sort_keys=True)
    assert json.loads(serialized) == canonical_report
    lowered = serialized.lower()
    for forbidden in (
        "truth_family_id",
        "family_ids",
        "left_index",
        "right_index",
        "component_members",
        "edge_list",
        "review_id",
        "review_text",
    ):
        assert forbidden not in lowered
    assert canonical_report["artifact_release_gate"]["passed"] is True
    assert all(canonical_report["artifact_release_gate"]["checks"].values())
    assert_aggregate_report_safe(canonical_report)


def test_fuzzy_cli_writes_separate_safe_artifact(
    canonical_report: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "review_reliability.cli.fuzzy_duplicate_reference_benchmark",
        lambda *, enforce_release_gate: canonical_report,
    )
    output = tmp_path / "fuzzy-report.json"
    assert main(["fuzzy-benchmark", "--output", str(output)]) == 0
    written = json.loads(output.read_text(encoding="utf-8"))
    assert written["artifact_release_gate"]["passed"] is True
    assert written["synthetic_adoption_gate"]["passed"] is False
    assert "adoption gate failed" in capsys.readouterr().out
    assert_aggregate_report_safe(written)

    with pytest.raises(SystemExit):
        main(["fuzzy-benchmark", "--rows", "10"])


def test_fixture_hash_changes_when_authored_truth_or_text_changes() -> None:
    rows = list(_generate_planted_fixture(EVALUATION_SEEDS[0]))
    original_hash = _fixture_hash(tuple(rows))
    first = rows[0]
    rows[0] = _PlantedText(
        text=first.text + " changed",
        truth_family=first.truth_family,
        transformation=first.transformation,
        contrast_family=first.contrast_family,
        hard_negative_kind=first.hard_negative_kind,
    )
    assert _fixture_hash(tuple(rows)) != original_hash
