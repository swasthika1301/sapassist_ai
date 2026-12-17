import json
from pathlib import Path

from src.dataset_utils import normalize_module, normalize_priority, parse_json_completion
from src.preprocessing import exact_deduplicate, split_records
from src.data_validation import validate_records


def record(ticket="Unable to create purchase order"):
    return {
        "instruction": "Analyze the following SAP support ticket.",
        "input": ticket,
        "output": {
            "sap_module": "SAP MM",
            "issue_category": "Purchase Order Processing",
            "priority": "High",
            "issue_summary": "Purchase order creation failure",
            "troubleshooting_steps": ["Inspect the error message"],
            "recommended_next_action": "Investigate purchasing document",
        },
    }


def test_json_parsing_accepts_object_and_string():
    assert parse_json_completion('{"priority":"High"}')["priority"] == "High"
    assert parse_json_completion({"priority": "Low"})["priority"] == "Low"
    assert parse_json_completion("not json") is None


def test_module_and_priority_normalization():
    assert normalize_module("Materials Management") == "SAP MM"
    assert normalize_priority("Critical") == "Critical"
    assert normalize_module("SAP ZZ") is None
    assert normalize_priority("P1") is None


def test_missing_values_and_invalid_labels_are_reported():
    source = {
        "Enhanced prompt": "",
        "Enhanced completion": '{"sap_module":"Other","priority":"Urgent","issue_category":"","issue_summary":"","troubleshooting_steps":[],"recommended_next_action":""}',
    }
    report = validate_records([source])
    assert report["invalid_records"] == 1
    assert any("Invalid SAP module" in error["error"] for error in report["errors"])
    assert any("Invalid priority" in error["error"] for error in report["errors"])


def test_duplicate_detection():
    source = {"input": "Unable to create a PO", "output": json.dumps(record()["output"])}
    report = validate_records([source, source])
    assert report["duplicate_count"] >= 1


def test_preprocessing_deduplicates_and_splits():
    records = [record(), record(), record("Vendor master cannot be changed"),
               record("Goods receipt failed"), record("Sales order blocked")]
    unique = exact_deduplicate(records)
    assert len(unique) == 4
    train, validation, test = split_records(unique, seed=42)
    assert len(train) + len(validation) + len(test) == len(unique)
