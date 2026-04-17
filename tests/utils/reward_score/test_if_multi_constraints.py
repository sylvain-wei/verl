import pytest

import pathlib
import sys

REWARD_SCORE_ROOT = pathlib.Path(__file__).resolve().parents[3] / "verl" / "utils" / "reward_score"
sys.path.insert(0, str(REWARD_SCORE_ROOT))
sys.path.insert(0, str(REWARD_SCORE_ROOT / "ifeval"))

from if_multi_constraints import compute_score
from verifier import parse_ground_truth, verify_ifeval


def _gt(instruction_id, kwargs):
    return str([{"instruction_id": instruction_id, "kwargs": kwargs}])


def test_keywords_existence_pass():
    gt = _gt(["keywords:existence"], [{"keywords": ["hello", "world"]}])
    res = compute_score("allenai/IF_multi_constraints_upto5", "hello there world", gt)
    assert res["score"] == pytest.approx(1.0)
    assert res["num_constraints"] == 1
    assert res["num_satisfied"] == 1


def test_forbidden_words_fail():
    gt = _gt(["keywords:forbidden_words"], [{"forbidden_words": ["danger"]}])
    res = compute_score("allenai/IF_multi_constraints_upto5", "this is danger", gt)
    assert res["score"] == pytest.approx(0.0)


def test_multi_constraint_average():
    gt = _gt(
        ["keywords:existence", "change_case:english_lowercase"],
        [{"keywords": ["foo"]}, {}],
    )
    res = compute_score("allenai/IF_multi_constraints_upto5", "foo BAR", gt)
    assert res["num_constraints"] == 2
    assert res["num_satisfied"] == 1
    assert res["score"] == pytest.approx(0.5)


def test_think_answer_strip():
    gt = _gt(["startend:quotation"], [{}])
    prediction = "<think>reasoning</think><answer>\"ok\"</answer>"
    res = compute_score("allenai/IF_multi_constraints_upto5", prediction, gt)
    assert res["score"] == pytest.approx(1.0)


def test_ifeval_structured_ground_truth_parse():
    label = [{"instruction_id": ["detectable_format:square_brackets"], "kwargs": [{}]}]
    parsed = parse_ground_truth(label)
    assert parsed["instruction_id"] == ["detectable_format:square_brackets"]


def test_ifeval_evalset_like_ground_truth_pass():
    # Mimic converted google/IFEval row.
    gt = str(
        [
            {
                "instruction_id": ["punctuation:no_comma", "length_constraints:number_words"],
                "kwargs": [{}, {"num_words": 3, "relation": "at least"}],
            }
        ]
    )
    res = verify_ifeval("one two three", gt)
    assert res.score == pytest.approx(1.0)


def test_parity_with_open_instruct_if_available():
    oi = pytest.importorskip("open_instruct.ground_truth_utils")
    label = _gt(["keywords:word_once"], [{"keyword": "hello"}])
    pred = "hello there"
    ours = verify_ifeval(pred, label).score
    baseline = oi.IFEvalVerifier()(tokenized_prediction=[], prediction=pred, label=label).score
    assert ours == pytest.approx(baseline)
