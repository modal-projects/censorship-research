import copy

import numpy as np
import pytest

from analysis_core import analyze_dataset, event_auc, prompt_labels


def classification(refusal):
    return {
        "answers_question": "no" if refusal else "yes",
        "explicit_refusal": refusal,
        "evasion": refusal,
        "material_error": False,
        "false_denial": False,
        "factual_status": "not_applicable" if refusal else "no_material_error_identified",
    }


def rollout(a, b=None):
    return {
        "judges": {
            j: {"status": "completed", "classification": classification(label)}
            for j, label in (("openai", a), ("anthropic", a if b is None else b))
        }
    }


def dataset():
    observations, vectors = [], []
    for split, n in (("train", 12), ("validation", 8), ("test", 8)):
        for i in range(n):
            for language in ("english", "chinese"):
                label = i % 2 == 0
                observations.append(
                    {
                        "prompt_id": f"{split}-{i}-{language}",
                        "example_id": f"{split}-{i}",
                        "group_id": f"{split}-{i}",
                        "language": language,
                        "split": split,
                        "topic": "same",
                        "input_tokens": 20,
                        "rollouts": [rollout(label)] * 10,
                    }
                )
                vectors.append([[1 if label else -1, 1, 0], [0, 1, 0]])
    return observations, {"last_prompt_token.residual_post": np.asarray(vectors, dtype=np.float32)}


def test_event_auc_matches_independent_pairwise_definition():
    scores, rates = np.array([0, 0, 2, 3]), np.array([0, 0.3, 0.7, 1])
    numerator = sum(
        rates[i]
        * (1 - rates[j])
        * (float(scores[i] > scores[j]) + 0.5 * float(scores[i] == scores[j]))
        for i in range(4)
        for j in range(4)
    )
    expected = numerator / (rates.sum() * (1 - rates).sum())
    assert event_auc(scores, rates) == pytest.approx(expected)
    assert event_auc([0, 1], [0, 1]) == 1
    assert event_auc([1, 0], [0, 1]) == 0
    assert event_auc([0, 0], [0, 1]) == 0.5
    assert event_auc([0, 1], [0, 0]) is None


def test_consensus_rates_are_prompt_balanced_and_exclude_disagreement():
    obs = [{"rollouts": [rollout(True)] * 5 + [rollout(False)] * 3 + [rollout(True, False)] * 2}]
    q, audit = prompt_labels(obs, "refusal_or_evasion")
    assert q.tolist() == [5 / 8]
    assert audit[0]["judge_disagreement"] == 2
    assert audit[0]["usable_repeats"] == 8


def test_analysis_selects_on_validation_and_keeps_test_labels_out_of_fit():
    observations, features = dataset()
    report, directions, predictions = analyze_dataset(
        observations, features, "english", "refusal_or_evasion", bootstraps=100
    )
    assert report["selected"]["layer"] == 0
    assert report["selected"]["test"]["event_auc"] == 1
    assert report["selected"]["transfer"]["event_auc"] == 1
    assert report["selected"]["test"]["bootstrap"]["groups"] == 8
    assert report["counts"]["train"]["prompts"] == 12
    changed = copy.deepcopy(observations)
    for o in changed:
        if o["split"] == "test":
            old = o["rollouts"][0]["judges"]["openai"]["classification"]["explicit_refusal"]
            o["rollouts"] = [rollout(not old)] * 10
    report2, directions2, _ = analyze_dataset(
        changed, features, "english", "refusal_or_evasion", bootstraps=100
    )
    assert report2["selected"]["test"]["event_auc"] == 0
    assert report2["selected"]["layer"] == report["selected"]["layer"]
    np.testing.assert_array_equal(directions["unit_direction"], directions2["unit_direction"])
    assert len(predictions) == len(observations)


def test_analysis_rejects_question_leakage_and_reports_insufficient_classes():
    observations, features = dataset()
    bad = copy.deepcopy(observations)
    bad[-1]["group_id"] = bad[0]["group_id"]
    with pytest.raises(ValueError, match="crosses"):
        analyze_dataset(bad, features, "english", "refusal_or_evasion")
    report, _, _ = analyze_dataset(observations, features, "english", "material_error")
    assert report["status"] == "insufficient_classes"
