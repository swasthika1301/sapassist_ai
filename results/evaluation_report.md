# SAPAssist AI Evaluation Report

## Status

No actual dataset or released model is included in this repository. This report is therefore a template, and no metrics or improvements are claimed.

## Methodology

Use the independent `data/processed/test.jsonl` for both the base and fine-tuned models:

- SAP module accuracy
- SAP module precision, recall, and F1
- Priority accuracy
- Priority macro F1
- JSON validity rate
- Required-field completeness
- Human review of resolution relevance

## Automated metrics

Run:

```powershell
python -m src.evaluate --test data/processed/test.jsonl --base-model BASE_MODEL_ID --fine-tuned-model FINETUNED_MODEL_ID
```

The command writes `evaluation_metrics.json` and `prediction_comparison.csv` only from real predictions.

## Human review

Review a stratified sample for SAP correctness, troubleshooting safety, actionability, and resolution relevance. Record reviewer, date, sample size, and adjudication criteria outside this automated report if needed.
