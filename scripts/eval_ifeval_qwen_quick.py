#!/usr/bin/env python3
"""
Quick IFEval verification for Qwen2.5 Instruct (or any HF causal LM with chat template).

Reads verl-format IFEval JSONL (e.g. data/ifeval/test.jsonl), runs generation, scores with
verl.utils.reward_score.ifeval.verifier.verify_ifeval (same rules as training).

Dependencies (same as verl IFEval scorer): torch, transformers, tqdm, langdetect, immutabledict, nltk.

Example:
  cd /path/to/Workspace/verl
  python scripts/eval_ifeval_qwen_quick.py \\
    --model Qwen/Qwen2.5-0.5B-Instruct \\
    --data-jsonl ../data/ifeval/test.jsonl

Smoke test (first 8 examples):
  python scripts/eval_ifeval_qwen_quick.py --model Qwen/Qwen2.5-0.5B-Instruct --max-samples 8
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Repo root: directory that contains the `verl` Python package (avoid `import verl` -> ray, etc.).
_VERL_REPO_ROOT = Path(__file__).resolve().parents[1]
_IFEVAL_DIR = _VERL_REPO_ROOT / "verl" / "utils" / "reward_score" / "ifeval"
_DEFAULT_DATA = (_VERL_REPO_ROOT.parent / "data" / "ifeval" / "test.jsonl").resolve()


def _load_verify_ifeval():
    """Load verify_ifeval from this repo without importing the top-level `verl` package."""
    if not _IFEVAL_DIR.is_dir():
        raise RuntimeError(f"IFEval scorer not found: {_IFEVAL_DIR}")

    pkg = "verl_ifeval_standalone"
    if pkg not in sys.modules:
        root = types.ModuleType(pkg)
        root.__path__ = [str(_IFEVAL_DIR)]
        sys.modules[pkg] = root

    def _load(name: str, filename: str):
        full = f"{pkg}.{name}"
        if full in sys.modules:
            return sys.modules[full]
        path = _IFEVAL_DIR / filename
        spec = importlib.util.spec_from_file_location(full, path)
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = pkg
        sys.modules[full] = mod
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod

    _load("instructions_util", "instructions_util.py")
    _load("instructions", "instructions.py")
    _load("instructions_registry", "instructions_registry.py")
    verifier = _load("verifier", "verifier.py")
    return verifier.verify_ifeval


verify_ifeval = _load_verify_ifeval()


def load_jsonl(path: Path, max_samples: int | None) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples is not None and len(rows) >= max_samples:
                break
    return rows


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="IFEval quick eval for Qwen2.5 Instruct")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HF model id or local path (default: Qwen2.5-0.5B-Instruct)",
    )
    parser.add_argument(
        "--data-jsonl",
        type=Path,
        default=_DEFAULT_DATA,
        help=f"IFEval JSONL path (default: {_DEFAULT_DATA})",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Only evaluate first N rows")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16", "fp32"],
        default="auto",
        help="Compute dtype (auto picks bf16 on CUDA if supported)",
    )
    parser.add_argument("--device-map", default="auto", help="transformers device_map (default: auto)")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="Download model to a temp dir and delete after loading (no persistent cache)",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        default=None,
        help="Optional JSONL path to write id, score, prediction per row",
    )
    args = parser.parse_args()

    if not args.data_jsonl.is_file():
        raise SystemExit(f"Data file not found: {args.data_jsonl}")

    rows = load_jsonl(args.data_jsonl, args.max_samples)
    if not rows:
        raise SystemExit("No rows loaded from JSONL")

    if args.dtype == "bf16":
        torch_dtype = torch.bfloat16
    elif args.dtype == "fp16":
        torch_dtype = torch.float16
    elif args.dtype == "fp32":
        torch_dtype = torch.float32
    else:
        torch_dtype = (
            torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        )

    _tmp_dir = tempfile.TemporaryDirectory() if args.no_cache else None
    cache_dir = _tmp_dir.name if _tmp_dir else None

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, cache_dir=cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        device_map=args.device_map,
        trust_remote_code=True,
        cache_dir=cache_dir,
    )
    model.eval()

    if _tmp_dir is not None:
        _tmp_dir.cleanup()

    pred_f = args.save_predictions.open("w", encoding="utf-8") if args.save_predictions else None

    sum_score = 0.0
    strict = 0
    total_constraints = 0
    total_satisfied = 0

    for ex in tqdm(rows, desc="IFEval"):
        messages = ex["prompt"]
        if not tokenizer.chat_template:
            raise SystemExit("Tokenizer has no chat_template; use an Instruct/chat model.")
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        in_len = inputs["input_ids"].shape[1]

        pad_id = tokenizer.pad_token_id
        if pad_id is None:
            pad_id = tokenizer.eos_token_id

        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )
        gen_ids = outputs[0, in_len:]
        answer = tokenizer.decode(gen_ids, skip_special_tokens=True)

        gt = ex["reward_model"]["ground_truth"]
        r = verify_ifeval(answer, gt)
        sum_score += r.score
        if r.score >= 1.0 - 1e-9:
            strict += 1
        total_constraints += r.num_constraints
        total_satisfied += r.num_satisfied

        if pred_f is not None:
            key = ex.get("key")
            extra = ex.get("extra_info") or {}
            rec = {
                "key": key,
                "extra_key": extra.get("key"),
                "score": r.score,
                "num_constraints": r.num_constraints,
                "num_satisfied": r.num_satisfied,
                "prediction": answer,
            }
            pred_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if pred_f is not None:
        pred_f.close()

    n = len(rows)
    print("--- IFEval ---")
    print(f"samples: {n}")
    print(f"mean per-sample score: {sum_score / n:.4f}")
    print(f"strict (all constraints): {strict / n:.4f}")
    if total_constraints:
        print(f"micro avg (sum satisfied / sum constraints): {total_satisfied / total_constraints:.4f}")
    print(f"total constraints: {total_constraints}, satisfied: {total_satisfied}")


if __name__ == "__main__":
    main()
