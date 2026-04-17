import ast
import json
from dataclasses import dataclass
from typing import Any

from langdetect import DetectorFactory

from .instructions_registry import INSTRUCTION_DICT

DetectorFactory.seed = 0


@dataclass
class IFEvalResult:
    score: float
    num_constraints: int
    num_satisfied: int


def remove_thinking_section(prediction: str) -> str:
    prediction = prediction.replace("<|assistant|>", "").strip()
    prediction = prediction.split("</think>")[-1]
    prediction = prediction.replace("<answer>", "").replace("</answer>", "")
    return prediction.strip()


def parse_ground_truth(label: Any) -> dict:
    obj = label
    if isinstance(obj, str):
        obj = ast.literal_eval(obj)
    if isinstance(obj, list):
        if not obj:
            raise ValueError("Empty ground_truth list")
        obj = obj[0]
    if isinstance(obj, str):
        obj = json.loads(obj)
    if not isinstance(obj, dict):
        raise TypeError(f"Unsupported ground_truth type: {type(obj)}")
    return obj


def verify_ifeval(prediction: str, label: Any) -> IFEvalResult:
    answer = remove_thinking_section(prediction)
    if not answer:
        return IFEvalResult(score=0.0, num_constraints=0, num_satisfied=0)

    try:
        constraint = parse_ground_truth(label)
    except Exception:
        return IFEvalResult(score=0.0, num_constraints=0, num_satisfied=0)

    instruction_keys = constraint.get("instruction_id", [])
    args_list = constraint.get("kwargs", [])
    if not instruction_keys:
        return IFEvalResult(score=0.0, num_constraints=0, num_satisfied=0)

    # Keep compatibility for malformed labels where kwargs is missing/shorter.
    if len(args_list) < len(instruction_keys):
        args_list = list(args_list) + [None] * (len(instruction_keys) - len(args_list))

    rewards: list[float] = []
    for instruction_key, args in zip(instruction_keys, args_list):
        checker_cls = INSTRUCTION_DICT.get(instruction_key)
        if checker_cls is None:
            rewards.append(0.0)
            continue
        non_none_args = {} if args is None else {k: v for k, v in args.items() if v is not None}
        checker = checker_cls(instruction_key)
        checker.build_description(**non_none_args)
        rewards.append(1.0 if checker.check_following(answer) else 0.0)

    num_constraints = len(rewards)
    num_satisfied = int(sum(rewards))
    score = 0.0 if num_constraints == 0 else num_satisfied / num_constraints
    return IFEvalResult(score=score, num_constraints=num_constraints, num_satisfied=num_satisfied)
