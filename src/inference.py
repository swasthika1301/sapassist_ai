"""Safe inference for released SAPAssist AI Hugging Face models."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from src.dataset_utils import VALID_MODULES, VALID_PRIORITIES, normalize_module, normalize_priority

logger = logging.getLogger("inference")


def validate_output(output: dict[str, Any]) -> dict[str, Any]:
    module = normalize_module(output.get("sap_module"))
    priority = normalize_priority(output.get("priority"))
    steps = output.get("troubleshooting_steps")
    if module not in VALID_MODULES:
        raise ValueError("Generated sap_module is missing or invalid")
    if priority not in VALID_PRIORITIES:
        raise ValueError("Generated priority is missing or invalid")
    if not isinstance(output.get("issue_category"), str) or not output["issue_category"].strip():
        raise ValueError("Generated issue_category is missing")
    if not isinstance(output.get("issue_summary"), str) or not output["issue_summary"].strip():
        raise ValueError("Generated issue_summary is missing")
    if not isinstance(steps, list) or not steps or any(not isinstance(step, str) or not step.strip() for step in steps):
        raise ValueError("Generated troubleshooting_steps is missing or malformed")
    if not isinstance(output.get("recommended_next_action"), str) or not output["recommended_next_action"].strip():
        raise ValueError("Generated recommended_next_action is missing")
    output["sap_module"] = module
    output["priority"] = priority
    return output


def parse_generated_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return validate_output(parsed)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return validate_output(parsed)
        except json.JSONDecodeError:
            pass
    raise ValueError("Model response did not contain valid required JSON")


class ModelInference:
    def __init__(
        self,
        model_id: str,
        temperature: float = 0.1,
        max_new_tokens: int = 512,
        token: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.token = token or os.getenv("HF_TOKEN")
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        if self.model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install transformers and torch to run model inference") from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            kwargs: dict[str, Any] = {"device_map": "auto", "torch_dtype": dtype}
        else:
            kwargs = {"torch_dtype": torch.float32}
            logger.warning("Loading on CPU; Mixtral inference may be slow or exceed memory")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, token=self.token, trust_remote_code=False
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, token=self.token, trust_remote_code=False, **kwargs
            )
        except Exception as exc:
            raise RuntimeError(f"Unable to load model '{self.model_id}': {exc}") from exc

    def predict(self, ticket_description: str) -> dict[str, Any]:
        if not isinstance(ticket_description, str) or not ticket_description.strip():
            raise ValueError("ticket_description must not be empty")
        self.load()
        prompt = (
            "Analyze the following SAP support ticket and return only valid JSON with exactly "
            "these fields: sap_module, issue_category, priority, issue_summary, "
            "troubleshooting_steps, recommended_next_action.\n\n"
            f"Ticket: {ticket_description.strip()}"
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        if getattr(self.model, "device", None):
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        try:
            import torch
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0,
                    temperature=max(self.temperature, 1e-5),
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            text = self.tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
        except Exception as exc:
            raise RuntimeError(f"Model generation failed: {exc}") from exc
        return parse_generated_json(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one SAPAssist inference")
    parser.add_argument("--model", default=os.getenv("SAPASSIST_MODEL_ID", "mistralai/Mixtral-8x7B-Instruct-v0.1"))
    parser.add_argument("--text", required=True)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    result = ModelInference(args.model, args.temperature, args.max_new_tokens).predict(args.text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
