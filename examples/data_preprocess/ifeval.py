"""
Preprocess IF datasets into verl parquet format.

Train: allenai/IF_multi_constraints_upto5
Test : google/IFEval
"""

import argparse
import os
from pathlib import Path

import datasets


TRAIN_DATASET_ID = "allenai/IF_multi_constraints_upto5"
TEST_DATASET_ID = "google/IFEval"
TARGET_DATA_SOURCE = "allenai/IF_multi_constraints_upto5"


def _build_train_record(example: dict) -> dict:
    return {
        "data_source": TARGET_DATA_SOURCE,
        "prompt": example["messages"],
        "ability": "instruction_following",
        "reward_model": {"style": "rule", "ground_truth": example["ground_truth"]},
        "extra_info": {
            "key": str(example.get("key", "")),
            "dataset": str(example.get("dataset", "")),
            "constraint_type": str(example.get("constraint_type", "")),
            "constraint": str(example.get("constraint", "")),
        },
    }


def _clean_kwargs(kwargs_list: list[dict]) -> list[dict]:
    cleaned = []
    for kwargs in kwargs_list:
        if kwargs is None:
            cleaned.append({})
        else:
            cleaned.append({k: v for k, v in kwargs.items() if v is not None})
    return cleaned


def _build_test_ground_truth(instruction_id_list: list[str], kwargs_list: list[dict]) -> str:
    obj = [{"instruction_id": instruction_id_list, "kwargs": _clean_kwargs(kwargs_list)}]
    return repr(obj)


def _build_test_record(example: dict) -> dict:
    prompt = [{"role": "user", "content": example["prompt"]}]
    ground_truth = _build_test_ground_truth(example["instruction_id_list"], example["kwargs"])
    return {
        "data_source": TARGET_DATA_SOURCE,
        "prompt": prompt,
        "ability": "instruction_following",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "key": f"ifeval_{example['key']}",
            "dataset": TEST_DATASET_ID,
            "constraint_type": "eval",
            "constraint": "",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_save_dir", default=None, help="Output directory.")
    args = parser.parse_args()

    default_save_dir = Path(__file__).resolve().parents[3] / "data" / "ifeval"
    local_save_dir = os.path.expanduser(args.local_save_dir) if args.local_save_dir else str(default_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    train_ds = datasets.load_dataset(TRAIN_DATASET_ID, split="train")
    print(f"[train] raw rows: {len(train_ds)}")
    train_ds = train_ds.map(_build_train_record)
    # Keep first item for duplicated key.
    train_df = train_ds.to_pandas()
    train_df["__key__"] = train_df["extra_info"].map(lambda x: x.get("key", ""))
    train_df = train_df.drop_duplicates(subset=["__key__"], keep="first").drop(columns=["__key__"])
    train_path = os.path.join(local_save_dir, "train.parquet")
    datasets.Dataset.from_pandas(train_df, preserve_index=False).to_parquet(train_path)
    print(f"[train] saved: {train_path}, rows: {len(train_df)}")

    test_ds = datasets.load_dataset(TEST_DATASET_ID, split="train")
    print(f"[test] raw rows: {len(test_ds)}")
    test_ds = test_ds.map(_build_test_record)
    test_path = os.path.join(local_save_dir, "test.parquet")
    test_ds.to_parquet(test_path)
    print(f"[test] saved: {test_path}, rows: {len(test_ds)}")


if __name__ == "__main__":
    main()
