"""Shared utilities for loading and normalizing SAP instruction data."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable

VALID_MODULES = ("SAP MM", "SAP SD", "SAP FI", "SAP HCM", "SAP EWM")
VALID_PRIORITIES = ("Low", "Medium", "High", "Critical")

PROMPT_ALIASES = (
    "input", "ticket", "ticket_description", "question",
    "instruction", "prompt", "enhanced_prompt", "enhanced prompt",
)
COMPLETION_ALIASES = (
    "output", "completion", "enhanced_completion", "enhanced completion",
    "answer", "response",
)

PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?\d[\d\s().-]{7,}\d)\b"),
    "personnel_id": re.compile(r"\b(?:employee|personnel|staff)\s*(?:id|#)?[\s:_-]*[A-Z0-9-]{4,}\b", re.I),
}


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load JSON, JSONL, or CSV records from a file."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        if isinstance(value, list):
            return [record for record in value if isinstance(record, dict)]
        if isinstance(value, dict):
            for key in ("records", "data", "items"):
                nested = value.get(key)
                if isinstance(nested, list):
                    return [record for record in nested if isinstance(record, dict)]
            return [value]
        raise ValueError(f"Unsupported JSON root in {path}")
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"JSONL record at line {line_number} is not an object")
                records.append(record)
        return records
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    raise ValueError(f"Unsupported file format: {suffix}")


def discover_dataset_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.exists():
        return []
    return sorted(
        path for path in input_path.iterdir()
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl", ".csv"}
    )


def first_present(record: dict[str, Any], aliases: Iterable[str]) -> Any:
    lookup = {re.sub(r"[^a-z0-9]", "", str(key).lower()): value for key, value in record.items()}
    for alias in aliases:
        key = re.sub(r"[^a-z0-9]", "", alias.lower())
        if key in lookup and lookup[key] is not None:
            return lookup[key]
    return None


def parse_json_completion(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def normalize_module(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    compact = re.sub(r"\s+", " ", value.strip()).upper()
    compact = compact.replace("HUMAN CAPITAL MANAGEMENT", "HCM")
    compact = compact.replace("MATERIALS MANAGEMENT", "MM")
    compact = compact.replace("SALES AND DISTRIBUTION", "SD")
    compact = compact.replace("FINANCIAL ACCOUNTING", "FI")
    compact = compact.replace("EXTENDED WAREHOUSE MANAGEMENT", "EWM")
    match = re.search(r"\b(MM|SD|FI|HCM|EWM)\b", compact)
    return f"SAP {match.group(1)}" if match else None


def normalize_priority(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    aliases = {"low": "Low", "medium": "Medium", "high": "High", "critical": "Critical",
               }
    return aliases.get(normalized)


def normalize_record(record: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize supported export aliases into a canonical instruction/output record."""
    instruction = first_present(record, PROMPT_ALIASES)
    completion = first_present(record, COMPLETION_ALIASES)

    if isinstance(instruction, dict):
        instruction = first_present(instruction, PROMPT_ALIASES)
    if isinstance(completion, dict):
        output = completion
    else:
        output = parse_json_completion(completion)
    if not isinstance(instruction, str) or not isinstance(output, dict):
        return None

    output_module = first_present(output, ("sap_module", "module", "SAP module"))
    output_priority = first_present(output, ("priority", "severity"))
    steps = first_present(output, ("troubleshooting_steps", "troubleshooting", "steps"))
    if not isinstance(steps, list):
        steps = []

    return {
        "instruction": "Analyze the following SAP support ticket.",
        "input": instruction.strip(),
        "output": {
            "sap_module": normalize_module(output_module),
            "issue_category": str(output.get("issue_category") or output.get("category") or "").strip(),
            "priority": normalize_priority(output_priority),
            "issue_summary": str(output.get("issue_summary") or output.get("summary") or "").strip(),
            "troubleshooting_steps": [str(step).strip() for step in steps if isinstance(step, str) and str(step).strip()],
            "recommended_next_action": str(
                output.get("recommended_next_action") or output.get("next_action") or ""
            ).strip(),
        },
    }


def canonical_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def detect_pii(text: str) -> list[str]:
    found: list[str] = []
    for name, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            found.append(name)
    return found
