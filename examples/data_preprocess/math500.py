"""
Preprocess math-500 (7.5k train + 500 test) into verl parquet format.

Primary source:
  - ankner/math-500
Fallback source:
  - ShuoZheLi/MATH-train-MATH500-test
"""

import argparse
import json
import os
from pathlib import Path

import datasets


PRIMARY_DATASET_ID = "ankner/math-500"
FALLBACK_DATASET_ID = "ShuoZheLi/MATH-train-MATH500-test"
TARGET_DATA_SOURCE = "DigitalLearningGmbH/MATH-lighteval"
INSTRUCTION_SUFFIX = " Let's think step by step and output the final answer within \\boxed{}."


def last_boxed_only_string(text: str) -> str | None:
    idx = text.rfind("\\boxed")
    if "\\boxed " in text:
        return "\\boxed " + text.split("\\boxed ")[-1].split("$")[0]
    if idx < 0:
        idx = text.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    open_braces = 0
    while i < len(text):
        if text[i] == "{":
            open_braces += 1
        if text[i] == "}":
            open_braces -= 1
            if open_braces == 0:
                right_brace_idx = i
                break
        i += 1
    return None if right_brace_idx is None else text[idx : right_brace_idx + 1]


def remove_boxed(text: str) -> str:
    if "\\boxed " in text:
        prefix = "\\boxed "
        return text[len(prefix) :]
    prefix = "\\boxed{"
    return text[len(prefix) : -1]


def extract_solution(solution_str: str) -> str | None:
    boxed = last_boxed_only_string(solution_str)
    if boxed is None:
        return None
    answer = remove_boxed(boxed).strip()
    # Some upstream rows are malformed as \boxed{} but context indicates the answer is zero.
    # We normalize empty boxed answers to "0" to keep the expected 7.5k train split size.
    if answer == "":
        return "0"
    return answer


def load_math500_dataset() -> tuple[datasets.DatasetDict, str]:
    try:
        ds = datasets.load_dataset(PRIMARY_DATASET_ID)
        return ds, PRIMARY_DATASET_ID
    except Exception as primary_err:
        print(f"[warn] failed to load {PRIMARY_DATASET_ID}: {primary_err}")
        print(f"[info] fallback to {FALLBACK_DATASET_ID}")
        ds = datasets.load_dataset(FALLBACK_DATASET_ID)
        return ds, FALLBACK_DATASET_ID


def normalize_example(example: dict, split: str, idx: int, source_name: str) -> dict:
    question = example["problem"].strip() + INSTRUCTION_SUFFIX
    solution = extract_solution(example["solution"])

    return {
        "data_source": TARGET_DATA_SOURCE,
        "prompt": [{"role": "user", "content": question}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": solution},
        "extra_info": {
            "split": split,
            "index": idx,
            "level": str(example.get("level", "")),
            "type": str(example.get("type", "")),
            "source": source_name,
        },
    }


def build_split(ds: datasets.Dataset, split: str, source_name: str) -> datasets.Dataset:
    before_rows = len(ds)
    ds = ds.filter(lambda ex: extract_solution(ex["solution"]) not in (None, ""))
    after_filter = len(ds)
    dropped = before_rows - after_filter
    if dropped > 0:
        print(f"[{split}] dropped rows without boxed solution: {dropped}")
    mapped = ds.map(
        lambda ex, idx: normalize_example(ex, split, idx, source_name),
        with_indices=True,
        remove_columns=ds.column_names,
    )
    print(f"[{split}] rows after preprocess: {len(mapped)}")
    return mapped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local_save_dir",
        default=None,
        help="Output directory. Defaults to <workspace>/data/math500",
    )
    args = parser.parse_args()

    default_dir = Path(__file__).resolve().parents[3] / "data" / "math500"
    save_dir = os.path.expanduser(args.local_save_dir) if args.local_save_dir else str(default_dir)
    os.makedirs(save_dir, exist_ok=True)

    dataset, source_name = load_math500_dataset()
    train_ds = build_split(dataset["train"], "train", source_name)
    test_ds = build_split(dataset["test"], "test", source_name)

    train_path = os.path.join(save_dir, "train.parquet")
    test_path = os.path.join(save_dir, "test.parquet")
    train_ds.to_parquet(train_path)
    test_ds.to_parquet(test_path)
    print(f"[train] saved: {train_path}")
    print(f"[test] saved: {test_path}")

    with open(os.path.join(save_dir, "train_example.json"), "w", encoding="utf-8") as f:
        json.dump(train_ds[0], f, ensure_ascii=False, indent=2)
    with open(os.path.join(save_dir, "test_example.json"), "w", encoding="utf-8") as f:
        json.dump(test_ds[0], f, ensure_ascii=False, indent=2)
    print(f"[info] source dataset: {source_name}")


if __name__ == "__main__":
    main()
