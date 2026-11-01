"""Metric definitions are the contract every optimisation is judged against, so they are tested
against hand-computed values rather than against the implementation's own output.
"""
import math

import pytest

from fastdecide.metrics import (
    answer_distribution,
    argmax_label,
    ece,
    expected_level,
    gold_label,
    score_decisions,
)


def test_distribution_is_normalised_for_both_shapes():
    assert answer_distribution({"type": "noul", "noul": 0.25}) == {"false": pytest.approx(0.75), "true": 0.25}
    assert answer_distribution({"type": "choice", "probabilities": {"a": 0.6, "b": 0.4}}) == {"a": 0.6, "b": 0.4}


def test_argmax_and_expected_level():
    assert argmax_label({"a": 0.1, "b": 0.7, "c": 0.2}) == "b"
    assert argmax_label({}) is None
    assert expected_level({"0": 0.0, "1": 0.0, "2": 1.0}) == pytest.approx(2.0)
    assert expected_level({"0": 0.5, "2": 0.5}) == pytest.approx(1.0)
    assert expected_level({"low": 1.0}) is None


def test_gold_label_normalises_booleans():
    assert gold_label({"label": True}) == "true"
    assert gold_label({"label": False}) == "false"
    assert gold_label({"label": 2}) == "2"
    assert gold_label({}) is None


def test_ece_is_zero_when_confidence_matches_accuracy():
    # four confident-and-right, four unsure-and-wrong: each bin is perfectly calibrated
    assert ece([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [1, 1, 1, 1, 0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-9)


def test_ece_penalises_overconfidence():
    # all confident, half right -> ECE 0.5
    assert ece([1.0] * 4 + [1.0] * 4, [1, 1, 1, 1, 0, 0, 0, 0]) == pytest.approx(0.5, abs=1e-6)


def test_score_decisions_computes_the_published_metrics():
    question = {"type": "choice"}
    gold = {"label": "a", "probabilities": {"a": 0.9, "b": 0.1}}
    right = {"type": "choice", "choice": "a", "probabilities": {"a": 0.8, "b": 0.2}}
    wrong = {"type": "choice", "choice": "b", "probabilities": {"a": 0.2, "b": 0.8}}
    report = score_decisions([(question, gold, right), (question, gold, wrong)])
    assert report["decisions"] == 2
    assert report["accuracy"] == pytest.approx(0.5)
    assert report["soft_accuracy"] == pytest.approx(0.5)  # (0.8 + 0.2) / 2
    # brier: (0.8-1)^2 + (0.2-0)^2 = 0.08 ; (0.2-1)^2 + (0.8-0)^2 = 1.28 -> mean 0.68
    assert report["brier"] == pytest.approx(0.68)
    assert report["accuracy_by_type"]["choice"] == pytest.approx(0.5)


def test_score_mae_and_level_accuracy():
    question = {"type": "score"}
    gold = {"label": 2, "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0}}
    answer = {"type": "score", "score": 1.6, "probabilities": {"0": 0.0, "1": 0.4, "2": 0.6}}
    report = score_decisions([(question, gold, answer)])
    assert report["score_mae"] == pytest.approx(0.4)
    assert report["score_level_accuracy"] == pytest.approx(1.0)  # round(1.6) == 2


def test_missing_answers_are_counted_not_silently_skipped():
    report = score_decisions([({"type": "noul"}, {"label": "true"}, None)])
    assert report["decisions"] == 0
    assert report["missing"] == 1
    assert report["accuracy"] is None
