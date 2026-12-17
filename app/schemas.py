"""Pydantic API schemas."""

from typing import List

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    ticket_description: str = Field(..., min_length=3, max_length=10000)


class BatchPredictionRequest(BaseModel):
    tickets: List[str] = Field(..., min_length=1, max_length=16)


class PredictionResponse(BaseModel):
    sap_module: str
    issue_category: str
    priority: str
    issue_summary: str
    troubleshooting_steps: List[str]
    recommended_next_action: str
