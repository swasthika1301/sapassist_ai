"""Singleton wrapper around SAPAssist inference."""

from __future__ import annotations

import os
from typing import Any

from src.inference import ModelInference


class ModelService:
    def __init__(self) -> None:
        model_id = os.getenv("SAPASSIST_MODEL_ID", "mistralai/Mixtral-8x7B-Instruct-v0.1")
        temperature = float(os.getenv("SAPASSIST_TEMPERATURE", "0.1"))
        max_tokens = int(os.getenv("SAPASSIST_MAX_NEW_TOKENS", "512"))
        self.engine = ModelInference(model_id, temperature, max_tokens)
        self.available = False
        self.load_error: str | None = None

    def startup(self) -> None:
        try:
            self.engine.load()
            self.available = True
        except Exception as exc:
            self.available = False
            self.load_error = str(exc)

    def predict(self, ticket: str) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError(self.load_error or "Model is not available")
        return self.engine.predict(ticket)


model_service = ModelService()
