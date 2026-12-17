"""Validate exported SAP instruction datasets without modifying raw files."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from src.dataset_utils import (
    COMPLETION_ALIASES,
    PROMPT_ALIASES,
    VALID_MODULES,
    VALID_PRIORITIES,
    canonical_text,
    detect_pii,
    discover_dataset_files,
    load_records,
    normalize_module,
    normalize_priority,
    parse_json_completion,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("data_validation")


def _first(record: dict[str, Any], names: tuple[str, ...]) -> Any:
    lookup = {
        name.replace("_", "").replace(" ", "").lower(): value
        for name, value in record.items()
    }
    for name in names:
        normalized = name.replace("_", "").replace(" ", "").lower()
        if normalized in lookup:
            return lookup[normalized]
    return None


def validate_records(records: list[dict[str, Any]], source_name: str = "dataset") -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    module_counts: Counter[str] = Counter()
    priority_counts: Counter[str] = Counter()
    seen_exact: set[str] = set()
    duplicate_count = 0

    for index, record in enumerate(records, 1):
        record_errors: list[str] = []
        instruction = _first(record, PROMPT_ALIASES)
        completion = _first(record, COMPLETION_ALIASES)
        if not isinstance(instruction, str) or not instruction.strip():
            record_errors.append("Missing or non-string instruction/input")
        if completion is None:
            record_errors.append("Missing completion/output")

        output = parse_json_completion(completion)
        if completion is not None and output is None:
            record_errors.append("Invalid JSON completion")
        if output is not None:
            module = output.get("sap_module") or output.get("module")
            priority = output.get("priority") or output.get("severity")
            normalized_module = normalize_module(module)
            normalized_priority = normalize_priority(priority)
            if module is not None and normalized_module is None:
                record_errors.append(f"Invalid SAP module label: {module}")
            elif module is not None:
                module_counts[normalized_module] += 1
            else:
                record_errors.append("Missing SAP module")
            if priority is not None and normalized_priority is None:
                record_errors.append(f"Invalid priority label: {priority}")
            elif priority is not None:
                priority_counts[normalized_priority] += 1
            else:
                record_errors.append("Missing priority")

            for field in ("issue_category", "issue_summary", "troubleshooting_steps", "recommended_next_action"):
                if field not in output or output[field] is None or output[field] == "":
                    record_errors.append(f"Missing required field: {field}")
            steps = output.get("troubleshooting_steps") or output.get("troubleshooting") or output.get("steps")
            if not isinstance(steps, list) or not steps:
                record_errors.append("Empty troubleshooting_steps")
            elif any(not isinstance(step, str) or not step.strip() for step in steps):
                record_errors.append("Malformed troubleshooting_steps")

            text = f"{instruction or ''} {output.get('issue_summary', '')}".lower()
            if any(term in text for term in ("outage", "system down", "production down", "cannot transact")):
                if normalized_priority not in (None, "Critical", "High"):
                    record_errors.append(
                        f"Potential severity/priority inconsistency: input suggests Critical, output is {normalized_priority}"
                    )
            elif any(term in text for term in ("unable", "cannot", "blocked", "failure", "error")):
                if normalized_priority == "Low":
                    record_errors.append("Potential severity/priority inconsistency: input suggests High, output is Low")

        if isinstance(instruction, str):
            pii = detect_pii(instruction)
            if pii:
                record_errors.append("Potential personal identifiers: " + ", ".join(pii))
            duplicate_key = canonical_text(instruction)
            if duplicate_key in seen_exact:
                duplicate_count += 1
                record_errors.append("Exact or canonical duplicate record")
            else:
                seen_exact.add(duplicate_key)

        if record_errors:
            for message in record_errors:
                errors.append({"source": source_name, "record": index, "error": message})
        else:
            valid.append(record)

    return {
        "source": source_name,
        "total_records": len(records),
        "valid_records": len(valid),
        "invalid_records": len(records) - len(valid),
        "duplicate_count": duplicate_count,
        "module_distribution": dict(sorted(module_counts.items())),
        "priority_distribution": dict(sorted(priority_counts.items())),
        "valid_module_labels": list(VALID_MODULES),
        "valid_priority_labels": list(VALID_PRIORITIES),
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate SAPAssist AI datasets")
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    files = discover_dataset_files(Path(args.input))
    if not files:
        raise SystemExit(f"No supported JSON, JSONL, or CSV files found in {args.input}")

    all_records: list[dict[str, Any]] = []
    file_summaries: list[dict[str, Any]] = []
    all_errors: list[dict[str, Any]] = []
    for file in files:
        try:
            records = load_records(file)
        except (ValueError, OSError) as exc:
            all_errors.append({"source": file.name, "record": 0, "error": str(exc)})
            file_summaries.append({"source": file.name, "total_records": 0, "valid_records": 0,
                                   "invalid_records": 0, "duplicate_count": 0})
            continue
        report = validate_records(records, file.name)
        all_records.extend(records)
        all_errors.extend(report["errors"])
        file_summaries.append({key: report[key] for key in (
            "source", "total_records", "valid_records", "invalid_records",
            "duplicate_count", "module_distribution", "priority_distribution",
        )})

    combined = validate_records(all_records, "combined")
    combined["files"] = file_summaries
    combined["errors"] = all_errors
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "validation_report.json").open("w", encoding="utf-8") as handle:
        json.dump(combined, handle, indent=2)
    with (output_dir / "validation_errors.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "record", "error"])
        writer.writeheader()
        writer.writerows(all_errors)
    logger.info("Validated %s records: %s valid, %s invalid",
                combined["total_records"], combined["valid_records"], combined["invalid_records"])


if __name__ == "__main__":
    main()
