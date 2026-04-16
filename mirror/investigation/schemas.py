"""Pydantic schemas for investigation workflow."""

from __future__ import annotations

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    source_type: str
    chunk_id: str
    why_it_matters: str
    strength: str = Field(default="exact_fact")


class FraudDecision(BaseModel):
    transaction_id: str
    label: str
    confidence: float
    risk_score: float
    short_rationale: str
    key_reasons: list[str]
    evidence_used: list[EvidenceItem]
    missing_information: list[str]


class InvestigationRecord(BaseModel):
    transaction_id: str
    anchors: dict
    features: dict
    evidence_for_legitimate: list[EvidenceItem]
    evidence_for_fraud: list[EvidenceItem]
    uncertainties: list[str]
    decision: FraudDecision
