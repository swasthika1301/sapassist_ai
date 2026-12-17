"""Evaluate base and fine-tuned models against the independent test split."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

from src.dataset_utils import VALID_MODULES, VALID_PRIORITIES

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("evaluate")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SAPAssist model predictions")
    parser.add_argument("--test", default="data/processed/test.jsonl")
    parser.add_argument("--base-model")
    parser.add_argument("--fine-tuned-model")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    test_path = Path(args.test)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(test_path) if test_path.exists() else []
    metrics: dict[str, Any] = {
        "test_record_count": len(records),
        "test_file": str(test_path),
        "base_model": args.base_model,
        "fine_tuned_model": args.fine_tuned_model,
        "automated_metrics": None,
        "human_review": {
            "status": "not_run",
            "framework": "Review issue_summary and troubleshooting_steps for SAP accuracy, safety, and actionability.",
        },
        "notes": ["No fabricated scores were generated.", "Actual evaluation requires model artifacts and the independent test split."],
    }
    if records and args.base_model and args.fine_tuned_model:
        try:
            from sklearn.metrics import accuracy_score, classification_report
        except ImportError as exc:
            raise SystemExit(f"Evaluation dependency unavailable: {exc}") from exc
        from src.inference import ModelInference

        base = ModelInference(args.base_model)
        tuned = ModelInference(args.fine_tuned_model)
        comparison: list[dict[str, Any]] = []
        for model_name, engine in (("base", base), ("fine_tuned", tuned)):
            module_true: list[str] = []
            module_pred: list[str] = []
            priority_true: list[str] = []
            priority_pred: list[str] = []
            json_valid = 0
            complete = 0
            for record in records:
                expected = record["output"]
                module_true.append(expected["sap_module"])
                priority_true.append(expected["priority"])
                try:
                    predicted = engine.predict(record["input"])
                    json_valid += 1
                    required = ("sap_module", "issue_category", "priority", "issue_summary",
                                "troubleshooting_steps", "recommended_next_action")
                    if all(field in predicted for field in required):
                        complete += 1
                    module_pred.append(predicted["sap_module"])
                    priority_pred.append(predicted["priority"])
                except Exception as exc:
                    logger.error("%s prediction failed: %s", model_name, exc)
                    module_pred.append("")
                    priority_pred.append("")

                comparison.append({
                    "model": model_name,
                    "ticket": record["input"],
                    "expected_module": expected["sap_module"],
                    "expected_priority": expected["priority"],
                })
            model_metrics = {
                "module_accuracy": accuracy_score(module_true, module_pred),
                "module_classification_report": classification_report(
                    module_true, module_pred, labels=VALID_MODULES, output_dict=True, zero_division=0
                ),
                "priority_accuracy": accuracy_score(priority_true, priority_pred),
                "priority_classification_report": classification_report(
                    priority_true, priority_pred, labels=VALID_PRIORITIES, output_dict=True, zero_division=0
                ),
                "json_validity_rate": json_valid / len(records),
                "required_field_completeness": complete / len(records),
            }
            if "models" not in metrics:
                metrics["models"] = {}
            metrics["models"][model_name] = model_metrics

        with (output_dir / "prediction_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            if comparison:
                writer = csv.DictWriter(handle, fieldnames=comparison[0].keys())
                writer.writeheader()
                writer.writerows(comparison)

    with (output_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with (output_dir / "evaluation_report.md").open("w", encoding="utf-8") as handle:
        handle.write("# SAPAssist AI Evaluation Report\n\n")
        handle.write("## Status\n\n")
        handle.write("No metrics are reported unless the independent test set and both model artifacts are provided.\n\n")
        handle.write("## Human Resolution Review\n\n")
        handle.write("- Criterion: SAP correctness\n- Criterion: troubleshooting actionability\n")
        handle.write("- Criterion: resolution relevance\n- Criterion: safety and privacy\n")
    logger.info("Wrote evaluation status to %s", output_dir)


if __name__ == "__main__":
    main()
