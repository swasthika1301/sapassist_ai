import pytest

from src.inference import parse_generated_json


def valid_output():
    return {
        "sap_module": "SAP MM",
        "issue_category": "Purchase Order Processing",
        "priority": "High",
        "issue_summary": "Purchase order creation failure",
        "troubleshooting_steps": ["Inspect the error"],
        "recommended_next_action": "Investigate document",
    }


def test_parse_generated_json():
    import json
    parsed = parse_generated_json(json.dumps(valid_output()))
    assert parsed["sap_module"] == "SAP MM"


def test_parse_generated_json_rejects_malformed_output():
    with pytest.raises(ValueError):
        parse_generated_json("not json")


def test_parse_generated_json_rejects_missing_fields():
    with pytest.raises(ValueError):
        parse_generated_json('{"sap_module":"SAP MM","priority":"High"}')
