# SAPAssist AI data

## Source

The source of truth is the instruction-tuning export produced by Adaption. Export files belong in `data/raw/`.

## Supported formats

- JSON: list of objects or an object containing `records`, `data`, or `items`
- JSONL: one JSON object per line
- CSV: one record per row

Prompt aliases include `instruction`, `prompt`, `Enhanced prompt`, `input`, and `ticket_description`. Completion aliases include `output`, `completion`, `Enhanced completion`, `answer`, and `response`. Completion values may be JSON objects or JSON strings.

## Canonical fields

```json
{
  "instruction": "Analyze the following SAP support ticket.",
  "input": "Unable to create a purchase order.",
  "output": {
    "sap_module": "SAP MM",
    "issue_category": "Purchase Order Processing",
    "priority": "High",
    "issue_summary": "Purchase order creation failure.",
    "troubleshooting_steps": ["Inspect the error message."],
    "recommended_next_action": "Investigate the purchasing document error."
  }
}
```

## Validation and processing

`src.data_validation` reports malformed rows, label errors, duplicates, PII indicators, missing fields, and severity inconsistencies without changing raw data. `src.preprocessing` removes exact duplicates, normalizes records, and creates stratified train, validation, and test splits with seed 42.

## Privacy

Do not commit support tickets containing customer data, employee identifiers, credentials, or secrets. Raw and processed datasets are ignored by `.gitignore`. Review PII flags before sharing exports.
