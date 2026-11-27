"""
build_sft_dataset.py
Builds Stratified 80% / 10% / 10% SFT Train / Validation / Test Splits (Priority 2).
Combines base clean JEE Chemistry records (D_base) with verified synthetic records (D_syn)
from outputs/sft_synthetic.jsonl (CD-NS-KG-MAS Eq. 3: D_aug = D_base U D_syn),
or splits custom/synthetic datasets deterministically by (topic, difficulty).
Writes:
  - outputs/sft_augmented_train.jsonl
  - outputs/sft_augmented_val.jsonl
  - outputs/sft_augmented_test.jsonl
  - outputs/sft_dataset_manifest.json
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import random
import argparse
from collections import Counter, defaultdict
from typing import List, Dict, Any, Tuple

import pandas as pd

from config import (
    CLEANED_DATA_PATH,
    OUTPUT_DIR,
    SFT_OUTPUT_JSONL,
    SFT_AUGMENTED_TRAIN_JSONL,
    SFT_AUGMENTED_VAL_JSONL,
    SFT_AUGMENTED_TEST_JSONL,
    SFT_DATASET_MANIFEST_JSON,
    DELETED_SYLLABUS_TOPICS,
)

FULL_NTA_CORPUS_PATH = os.path.join(OUTPUT_DIR, "full_nta_corpus_5088.csv")


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    if not path or not os.path.exists(path):
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
    return records


def _write_jsonl(records: List[Dict[str, Any]], path: str) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def load_base_sft_records(
    preprocessed_csv: str = CLEANED_DATA_PATH,
    full_corpus_csv: str = FULL_NTA_CORPUS_PATH,
    prune_deleted: bool = True,
) -> List[Dict[str, Any]]:
    """
    Loads clean text-only base JEE Chemistry questions and formats them into
    standard SFT JSONL records matching sft_synthetic.jsonl schema.
    """
    if not os.path.exists(preprocessed_csv):
        return []

    df_clean = pd.read_csv(preprocessed_csv)
    opt_lookup: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(full_corpus_csv):
        try:
            df_full = pd.read_csv(full_corpus_csv)
            for _, row in df_full.iterrows():
                qid = str(row.get("question_id", "")).strip()
                if qid:
                    opt_lookup[qid] = row.to_dict()
        except Exception:
            pass

    records = []
    for idx, row in df_clean.iterrows():
        topic = str(row.get("topic", "General Chemistry")).strip()
        t_low = topic.lower()
        if prune_deleted and (
            t_low in DELETED_SYLLABUS_TOPICS
            or "metallurgy" in t_low
            or "isolation of elements" in t_low
        ):
            continue

        qid = str(row.get("original_question_id", f"BASE_{idx:04d}")).strip()
        q_text = str(row.get("question", "")).strip()
        answer_expl = str(row.get("answer", "")).strip()
        difficulty = str(row.get("difficulty", "Moderate")).strip() or "Moderate"

        full_row = opt_lookup.get(qid, {})
        opts = []
        for idx_opt, letter in enumerate(["A", "B", "C", "D"], start=1):
            val = str(full_row.get(f"option_{idx_opt}", "")).strip()
            if val and val.lower() not in {"nan", "none"}:
                opts.append(f"({letter}) {val}")

        correct_opt = str(full_row.get("correct_option", "")).strip().upper()
        prompt_input = f"{q_text}\n\nOptions:\n" + "\n".join(opts) if opts else q_text
        if correct_opt in {"A", "B", "C", "D"}:
            completion = f"Explanation:\n{answer_expl}\n\nCorrect Answer: ({correct_opt})"
        else:
            completion = f"Explanation:\n{answer_expl}"

        records.append({
            "instruction": "Solve the following JEE Main Chemistry examination question step-by-step and provide the scientifically verified correct answer.",
            "input": prompt_input,
            "output": completion,
            "metadata": {
                "question_id": qid,
                "topic": topic,
                "subtopic": str(row.get("subtopic", "General")).strip(),
                "difficulty": difficulty,
                "question_type": str(full_row.get("question_type", "MCQ")),
                "question_format": "MCQ",
                "source": "NTA JEE Main Clean Text Corpus",
                "distractor_diagnostics": {},
            },
        })
    return records


def stratified_split(
    records: List[Dict[str, Any]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Performs stratified 80% / 10% / 10% split grouped by (topic, difficulty).
    Uses deterministic remainder allocation so small strata preserve exact proportions globally.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        meta = rec.get("metadata", {})
        topic = str(meta.get("topic", "General")).strip()
        diff = str(meta.get("difficulty", "Moderate")).strip()
        strata[(topic, diff)].append(rec)

    train_set: List[Dict[str, Any]] = []
    val_set: List[Dict[str, Any]] = []
    test_set: List[Dict[str, Any]] = []

    # Alternate remainder placement across small strata for exact 80/10/10 balance
    small_toggle = 0
    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        n = len(bucket)
        if n == 1:
            train_set.extend(bucket)
            continue
        elif n == 2:
            train_set.append(bucket[0])
            if small_toggle % 2 == 0:
                val_set.append(bucket[1])
            else:
                test_set.append(bucket[1])
            small_toggle += 1
            continue

        n_val = max(1 if n >= 5 else 0, int(round(n * val_ratio)))
        n_test = max(1 if n >= 8 else 0, int(round(n * test_ratio)))
        if n_val + n_test >= n:
            n_val = 1 if n >= 3 else 0
            n_test = 1 if n >= 4 else 0
        n_train = n - n_val - n_test

        train_set.extend(bucket[:n_train])
        val_set.extend(bucket[n_train : n_train + n_val])
        test_set.extend(bucket[n_train + n_val :])

    rng.shuffle(train_set)
    rng.shuffle(val_set)
    rng.shuffle(test_set)
    return train_set, val_set, test_set


def _distribution(records: List[Dict[str, Any]], field: str) -> Dict[str, int]:
    cnt = Counter()
    for rec in records:
        val = str(rec.get("metadata", {}).get(field, "Unknown"))
        cnt[val] += 1
    return dict(sorted(cnt.items()))


def build_sft_splits(
    synthetic_path: str = SFT_OUTPUT_JSONL,
    include_base_corpus: bool = True,
    train_path: str = SFT_AUGMENTED_TRAIN_JSONL,
    val_path: str = SFT_AUGMENTED_VAL_JSONL,
    test_path: str = SFT_AUGMENTED_TEST_JSONL,
    manifest_path: str = SFT_DATASET_MANIFEST_JSON,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Merges synthetic verified records with clean base records (D_aug = D_base U D_syn),
    executes stratified 80/10/10 splits, writes JSONL files, and saves manifest JSON.
    """
    syn_records = _load_jsonl(synthetic_path)
    base_records = load_base_sft_records() if include_base_corpus else []

    seen_inputs = set()
    merged: List[Dict[str, Any]] = []
    # Prioritize verified synthetic records first, then clean base corpus
    for rec in syn_records + base_records:
        inp_norm = str(rec.get("input", "")).strip().lower()
        if not inp_norm or inp_norm in seen_inputs:
            continue
        seen_inputs.add(inp_norm)
        merged.append(rec)

    train_set, val_set, test_set = stratified_split(merged, 0.80, 0.10, 0.10, seed=seed)

    _write_jsonl(train_set, train_path)
    _write_jsonl(val_set, val_path)
    _write_jsonl(test_set, test_path)

    manifest = {
        "total_records": len(merged),
        "synthetic_records": len(syn_records),
        "base_corpus_records": len(base_records),
        "split_ratios": {"train": 0.80, "val": 0.10, "test": 0.10},
        "split_sizes": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
        "topic_distribution": {
            "all": _distribution(merged, "topic"),
            "train": _distribution(train_set, "topic"),
            "val": _distribution(val_set, "topic"),
            "test": _distribution(test_set, "topic"),
        },
        "difficulty_distribution": {
            "all": _distribution(merged, "difficulty"),
            "train": _distribution(train_set, "difficulty"),
            "val": _distribution(val_set, "difficulty"),
            "test": _distribution(test_set, "difficulty"),
        },
        "files": {
            "train": train_path,
            "val": val_path,
            "test": test_path,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=4, ensure_ascii=False)

    print(
        f"[SFT Splitter] Built Train ({len(train_set)}) / Val ({len(val_set)}) / Test ({len(test_set)}) "
        f"from {len(merged)} records -> Manifest: {manifest_path}"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Build stratified 80/10/10 SFT train/val/test JSONL splits.")
    parser.add_argument("--synthetic", type=str, default=SFT_OUTPUT_JSONL, help="Synthetic JSONL path.")
    parser.add_argument("--synthetic-only", action="store_true", help="Split only synthetic records without base NTA corpus.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    build_sft_splits(
        synthetic_path=args.synthetic,
        include_base_corpus=not args.synthetic_only,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
