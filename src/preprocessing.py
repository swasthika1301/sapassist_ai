"""Normalize Adaption exports and create reproducible train/validation/test splits."""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from src.dataset_utils import canonical_text, discover_dataset_files, load_records, normalize_record

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("preprocessing")


def exact_deduplicate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        normalized = normalize_record(record)
        if normalized is None:
            continue
        output = normalized["output"]
        if not all((output["sap_module"], output["priority"], output["issue_category"],
                    output["issue_summary"], output["troubleshooting_steps"],
                    output["recommended_next_action"])):
            continue
        key = canonical_text(normalized["input"])
        if key and key not in seen:
            seen.add(key)
            unique.append(normalized)
    return unique


def split_records(
    records: list[dict[str, Any]],
    seed: int = 42,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratify by SAP module; small classes remain in training for a safe fallback."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["output"]["sap_module"]].append(record)
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for group in grouped.values():
        rng.shuffle(group)
        if len(group) < 3:
            train.extend(group)
            continue
        train_end = max(1, int(round(len(group) * train_ratio)))
        validation_end = train_end + max(1, int(round(len(group) * validation_ratio)))
        validation_end = min(validation_end, len(group) - 1)
        train.extend(group[:train_end])
        validation.extend(group[train_end:validation_end])
        test.extend(group[validation_end:])
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    return train, validation, test


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess SAPAssist AI data")
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    files = discover_dataset_files(Path(args.input))
    if not files:
        raise SystemExit(f"No supported source dataset found in {args.input}")
    records: list[dict[str, Any]] = []
    for file in files:
        records.extend(load_records(file))
    unique = exact_deduplicate(records)
    if not unique:
        raise SystemExit("No valid normalized records were found")
    train, validation, test = split_records(unique, seed=args.seed)
    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / "train.jsonl", train)
    write_jsonl(output_dir / "validation.jsonl", validation)
    write_jsonl(output_dir / "test.jsonl", test)
    logger.info("Wrote %s train, %s validation, and %s test records", len(train), len(validation), len(test))


if __name__ == "__main__":
    main()
