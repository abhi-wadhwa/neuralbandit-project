"""Independent negative fixtures for follow-up comparisons and class recall."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


compare = load("compare_followup_results")
classes = load("reference_v4_class_balance")


def tables(tmp_path, change=None):
    rows = [
        dict(
            environment="task",
            method="candidate",
            seed=str(seed),
            run_id=str(10000000000000000000 + seed),
            horizon="20000",
            regret="1000.0",
            elapsed_seconds="10",
            peak_rss_bytes="100",
        )
        for seed in (1, 2)
    ]
    paths = []
    for name in ("expected", "actual"):
        values = [dict(row) for row in rows]
        if name == "actual" and change:
            change(values)
        path = tmp_path / (name + ".csv")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(values)
        paths.append(path)
    return paths[1], paths[0]


def test_changed_regret_is_rejected(tmp_path):
    actual, expected = tables(tmp_path, lambda rows: rows[0].update(regret="1000.1"))
    with pytest.raises(ValueError, match="Scientific result differs: regret"):
        compare.check(actual, expected, 2)


def test_missing_seed_is_rejected(tmp_path):
    actual, expected = tables(tmp_path, lambda rows: rows.pop())
    with pytest.raises(ValueError, match="complete declared cohort"):
        compare.check(actual, expected, 2)


def test_duplicated_seed_is_rejected(tmp_path):
    actual, expected = tables(tmp_path, lambda rows: rows[0].update(seed="2"))
    with pytest.raises(ValueError, match="Missing, duplicated or changed"):
        compare.check(actual, expected, 2)


def test_runtime_and_rss_are_not_scientific_invariants(tmp_path):
    actual, expected = tables(
        tmp_path, lambda rows: rows[0].update(elapsed_seconds="999", peak_rss_bytes="200000")
    )
    result = compare.check(actual, expected, 2)
    assert result["maximum_absolute_numeric_difference"] == 0
    assert result["excluded_columns"] == ["elapsed_seconds", "peak_rss_bytes"]


def test_numeric_looking_run_ids_must_match_exactly(tmp_path):
    actual, expected = tables(tmp_path, lambda rows: rows[0].update(run_id="10000000000000000002"))
    with pytest.raises(ValueError, match="identity/count changed: run_id"):
        compare.check(actual, expected, 2)


def test_finite_continuous_roundoff_tolerance_is_explicit(tmp_path):
    actual, expected = tables(tmp_path, lambda rows: rows[0].update(regret="1000.0000001"))
    assert 0 < compare.check(actual, expected, 2)["maximum_absolute_numeric_difference"] < 1e-6


def test_identical_nonfinite_outcomes_are_rejected(tmp_path):
    actual, expected = tables(tmp_path)
    for path in (actual, expected):
        path.write_text(path.read_text().replace("1000.0", "nan"))
    with pytest.raises(ValueError, match="Nonfinite scientific field"):
        compare.check(actual, expected, 2)


def test_changed_development_selection_is_rejected(tmp_path):
    original = dict(
        eligible=True,
        selected_candidate="three_rates",
        best_candidate_even_if_ineligible="three_rates",
    )
    actual, expected = tmp_path / "actual.json", tmp_path / "expected.json"
    expected.write_text(json.dumps(original))
    actual.write_text(json.dumps(dict(original, selected_candidate="single25")))
    with pytest.raises(ValueError, match="Development selection changed"):
        compare.check_selection(actual, expected)


def test_recall_is_identifiable_without_wrong_action_labels():
    labels = np.array([0, 0, 1, 1, 1])
    rewards = np.array([1, 0, 1, 1, 0])
    support, correct, recall, macro, micro = classes.class_metrics(labels, rewards, 2)
    assert support.tolist() == [2, 3] and correct.tolist() == [1, 2]
    np.testing.assert_allclose(recall, [1 / 2, 2 / 3])
    assert macro == pytest.approx(7 / 12) and micro == pytest.approx(3 / 5)
    assert classes.class_metrics(labels, rewards, 3)[3] is None


def test_fixed_circular_relabeling_preserves_macro_recall():
    labels = np.repeat(np.arange(7), 3)
    rewards = (np.arange(21) % 3 != 1).astype(int)
    original = classes.class_metrics(labels, rewards)
    shifted = classes.class_metrics((labels + 4) % 7, rewards)
    np.testing.assert_array_equal(np.roll(original[2], 4), shifted[2])
    assert original[3:] == shifted[3:]


@pytest.mark.parametrize(
    "labels,rewards",
    [
        (np.array([], dtype=int), np.array([], dtype=int)),
        (np.array([0.5]), np.array([1])),
        (np.array([7]), np.array([1])),
        (np.array([0]), np.array([0.5])),
    ],
)
def test_invalid_recall_inputs_fail(labels, rewards):
    with pytest.raises(ValueError):
        classes.class_metrics(labels, rewards)
