"""Metrics for typed decisions, computed the way the upstream benchmark reports them.

Every function takes plain dictionaries so the numbers are independent of which engine produced
them — that is what makes an optimisation comparable to the baseline it replaced.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def answer_distribution(answer: Dict[str, Any]) -> Dict[str, float]:
    """The probability distribution of one answer, whatever primitive produced it."""
    if answer.get("type") == "noul":
        p = float(answer.get("noul", 0.5))
        return {"false": 1.0 - p, "true": p}
    probabilities = answer.get("probabilities") or {}
    return {str(label): float(value) for label, value in probabilities.items()}


def argmax_label(distribution: Dict[str, float]) -> Optional[str]:
    if not distribution:
        return None
    return max(distribution, key=distribution.get)


def expected_level(distribution: Dict[str, float]) -> Optional[float]:
    """Expected value of an ordinal distribution whose keys are level indices."""
    total = 0.0
    weight = 0.0
    for label, probability in distribution.items():
        try:
            level = float(label)
        except (TypeError, ValueError):
            return None
        total += level * probability
        weight += probability
    return total / weight if weight > 0 else None


def gold_label(gold: Dict[str, Any]) -> Optional[str]:
    label = gold.get("label")
    if label is None:
        return None
    if isinstance(label, bool):
        return "true" if label else "false"
    return str(label)


def _one_hot(labels: Sequence[str], target: str) -> List[float]:
    return [1.0 if label == target else 0.0 for label in labels]


def _confidence(probabilities: Dict[str, float]) -> float:
    """Entropy-based confidence, matching `laya.common.confidence_from_probs`."""
    values = [max(float(value), 1e-12) for value in probabilities.values()]
    k = len(values)
    if k < 2:
        return 1.0
    entropy = -sum(value * math.log(value) for value in values)
    return max(0.0, min(1.0, 1.0 - entropy / math.log(k)))


def ece(confidences: Sequence[float], correct: Sequence[int], bins: int = 15) -> Optional[float]:
    """Expected calibration error over confidence bins."""
    if not confidences:
        return None
    total = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        selected = [i for i, value in enumerate(confidences) if (value > low if index else value >= low) and value <= high]
        if not selected:
            continue
        mean_conf = sum(confidences[i] for i in selected) / len(selected)
        mean_acc = sum(correct[i] for i in selected) / len(selected)
        total += (len(selected) / len(confidences)) * abs(mean_conf - mean_acc)
    return round(total, 4)


def score_decisions(
    records: Iterable[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    """Score `(question, gold, answer)` triples.

    Returns overall accuracy, per-primitive accuracy, soft accuracy, Brier, ECE and score MAE.
    Follows the definitions in the upstream `BENCHMARKS.md`: accuracy is argmax agreement, soft
    accuracy is the probability the model gave the gold label, Brier is over the full distribution.
    """
    total = 0
    correct = 0
    by_type: Dict[str, Dict[str, int]] = {}
    soft: List[float] = []
    brier: List[float] = []
    confidences: List[float] = []
    correctness: List[int] = []
    score_errors: List[float] = []
    score_hits: List[int] = []
    missing = 0

    for question, gold, answer in records:
        if answer is None:
            missing += 1
            continue
        qtype = str(question.get("type") or gold.get("type") or "").lower()
        distribution = answer_distribution(answer)
        target = gold_label(gold)
        if target is None or not distribution:
            missing += 1
            continue

        total += 1
        by_type.setdefault(qtype, {"n": 0, "correct": 0})
        by_type[qtype]["n"] += 1

        predicted = argmax_label(distribution)
        is_correct = predicted == target
        correct += 1 if is_correct else 0
        by_type[qtype]["correct"] += 1 if is_correct else 0
        correctness.append(1 if is_correct else 0)
        confidences.append(_confidence(distribution))

        lookup = target if target in distribution else target.lower()
        soft.append(float(distribution.get(lookup, 0.0)))

        labels = list(distribution)
        if target in labels:
            one_hot = _one_hot(labels, target)
            brier.append(sum((distribution[label] - one_hot[i]) ** 2 for i, label in enumerate(labels)))

        if qtype == "score":
            expected = expected_level(distribution)
            try:
                gold_level = float(target)
            except (TypeError, ValueError):
                gold_level = None
            if expected is not None and gold_level is not None:
                score_errors.append(abs(expected - gold_level))
                score_hits.append(1 if round(expected) == gold_level else 0)

    def ratio(numerator: int, denominator: int) -> Optional[float]:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "decisions": total,
        "missing": missing,
        "accuracy": ratio(correct, total),
        "accuracy_by_type": {
            name: ratio(values["correct"], values["n"]) for name, values in sorted(by_type.items())
        },
        "n_by_type": {name: values["n"] for name, values in sorted(by_type.items())},
        "soft_accuracy": round(sum(soft) / len(soft), 4) if soft else None,
        "brier": round(sum(brier) / len(brier), 4) if brier else None,
        "ece": ece(confidences, correctness),
        "score_mae": round(sum(score_errors) / len(score_errors), 4) if score_errors else None,
        "score_level_accuracy": ratio(sum(score_hits), len(score_hits)),
    }
