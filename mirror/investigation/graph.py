"""LangGraph-based fraud investigation workflow."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd

from mirror.investigation.retrieval import HybridRetriever
from mirror.investigation.schemas import EvidenceItem, FraudDecision, InvestigationRecord
from mirror.llm.client import LLMClient
from mirror.llm.tracing import TraceHelper
from mirror.utils.io import read_json
from mirror.utils.text import ascii_key


class InvestigationState(TypedDict, total=False):
    transaction: dict[str, Any]
    anchors: dict[str, Any]
    queries: dict[str, Any]
    features: dict[str, float]
    evidence: dict[str, list[dict[str, Any]]]
    synthesis: dict[str, Any]
    decision: dict[str, Any]


def _read_prompt(name: str) -> str:
    return (Path(__file__).resolve().parents[1] / "prompts" / name).read_text(encoding="utf-8")


class FraudInvestigationGraph:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClient,
        model_fast: str | None,
        model_strong: str | None,
        tracer: TraceHelper,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.model_fast = model_fast
        self.model_strong = model_strong
        self.tracer = tracer
        self._graph = self._build_graph()

    def _build_graph(self):
        try:
            from langgraph.graph import END, StateGraph

            graph = StateGraph(InvestigationState)
            graph.add_node("TransactionProfilerAgent", self.transaction_profiler)
            graph.add_node("TransactionsRetrieverAgent", self.transactions_retriever)
            graph.add_node("UsersRetrieverAgent", self.users_retriever)
            graph.add_node("LocationsRetrieverAgent", self.locations_retriever)
            graph.add_node("SMSRetrieverAgent", self.sms_retriever)
            graph.add_node("MailsRetrieverAgent", self.mails_retriever)
            graph.add_node("AudioRetrieverAgent", self.audio_retriever)
            graph.add_node("EvidenceSynthesisAgent", self.evidence_synthesis)
            graph.add_node("FraudJudgeAgent", self.fraud_judge)

            graph.set_entry_point("TransactionProfilerAgent")
            graph.add_edge("TransactionProfilerAgent", "TransactionsRetrieverAgent")
            graph.add_edge("TransactionsRetrieverAgent", "UsersRetrieverAgent")
            graph.add_edge("UsersRetrieverAgent", "LocationsRetrieverAgent")
            graph.add_edge("LocationsRetrieverAgent", "SMSRetrieverAgent")
            graph.add_edge("SMSRetrieverAgent", "MailsRetrieverAgent")
            graph.add_edge("MailsRetrieverAgent", "AudioRetrieverAgent")
            graph.add_edge("AudioRetrieverAgent", "EvidenceSynthesisAgent")
            graph.add_edge("EvidenceSynthesisAgent", "FraudJudgeAgent")
            graph.add_edge("FraudJudgeAgent", END)
            return graph.compile()
        except Exception:
            class _Fallback:
                def __init__(self, owner: "FraudInvestigationGraph") -> None:
                    self.owner = owner

                def invoke(self, initial: InvestigationState) -> InvestigationState:
                    s = dict(initial)
                    for fn in [
                        self.owner.transaction_profiler,
                        self.owner.transactions_retriever,
                        self.owner.users_retriever,
                        self.owner.locations_retriever,
                        self.owner.sms_retriever,
                        self.owner.mails_retriever,
                        self.owner.audio_retriever,
                        self.owner.evidence_synthesis,
                        self.owner.fraud_judge,
                    ]:
                        s = fn(s)
                    return s

            return _Fallback(self)

    def invoke(self, transaction: dict[str, Any]) -> InvestigationRecord:
        state = self._graph.invoke({"transaction": transaction})
        evidence_legit = [EvidenceItem(**x) for x in state["synthesis"].get("evidence_for_legitimate", [])]
        evidence_fraud = [EvidenceItem(**x) for x in state["synthesis"].get("evidence_for_fraud", [])]
        decision = FraudDecision(**state["decision"])
        return InvestigationRecord(
            transaction_id=str(transaction.get("transaction_id", "")),
            anchors=state["anchors"],
            features=state.get("features", {}),
            evidence_for_legitimate=evidence_legit,
            evidence_for_fraud=evidence_fraud,
            uncertainties=state["synthesis"].get("uncertainties", []),
            decision=decision,
        )

    def transaction_profiler(self, state: InvestigationState) -> InvestigationState:
        tx = state["transaction"]
        ts = _parse_time(tx.get("timestamp"))
        window_start = (ts - timedelta(hours=24)).isoformat() if ts else None
        window_end = (ts + timedelta(hours=24)).isoformat() if ts else None
        anchors = {
            "transaction_id": tx.get("transaction_id"),
            "sender_id": tx.get("sender_id"),
            "recipient_id": tx.get("recipient_id"),
            "sender_iban": tx.get("sender_iban") or tx.get("iban"),
            "recipient_iban": tx.get("recipient_iban"),
            "location": tx.get("location") or tx.get("city"),
            "timestamp": tx.get("timestamp"),
            "amount": tx.get("amount"),
            "transaction_type": tx.get("transaction_type"),
            "payment_method": tx.get("payment_method"),
            "description": tx.get("description"),
        }
        query_terms = [str(v) for v in anchors.values() if v not in (None, "", "nan")]
        return {"anchors": anchors, "queries": {"semantic_query": " | ".join(query_terms), "window_start": window_start, "window_end": window_end}, "evidence": {}}

    def transactions_retriever(self, state: InvestigationState) -> InvestigationState:
        a = state["anchors"]
        exact = self.retriever.exact("transactions", "sender_id = ?", (a.get("sender_id"),), limit=200) if a.get("sender_id") else pd.DataFrame()
        sem = self.retriever.semantic("transactions", state["queries"]["semantic_query"], top_k=8)
        feats = compute_transaction_features(a, exact)
        ev = [
            {"source_type": "transactions", "chunk_id": x.get("chunk_id", ""), "why_it_matters": x.get("text", "")[:220], "strength": "inferred_correlation"}
            for x in sem
        ]
        if feats["new_recipient_iban_score"] > 0.7:
            ev.append({"source_type": "transactions", "chunk_id": str(a.get("transaction_id")), "why_it_matters": "recipient IBAN appears new for sender", "strength": "exact_fact"})
        state["features"] = feats
        state["evidence"]["transactions"] = ev
        return state

    def users_retriever(self, state: InvestigationState) -> InvestigationState:
        a = state["anchors"]
        ev: list[dict[str, Any]] = []
        if a.get("sender_id"):
            users = self.retriever.exact("users", "user_id = ?", (a["sender_id"],), limit=3)
            for _, row in users.iterrows():
                ev.append({"source_type": "users", "chunk_id": str(row.get("user_id", "")), "why_it_matters": f"sender profile salary={row.get('salary')} city={row.get('city') or row.get('residence')}", "strength": "exact_fact"})
        sem = self.retriever.semantic("users", state["queries"]["semantic_query"], top_k=5)
        ev += [{"source_type": "users", "chunk_id": s["chunk_id"], "why_it_matters": s["text"][:220], "strength": "weak_clue"} for s in sem]
        state["evidence"]["users"] = ev
        return state

    def locations_retriever(self, state: InvestigationState) -> InvestigationState:
        a = state["anchors"]
        ev: list[dict[str, Any]] = []
        if a.get("sender_id"):
            locs = self.retriever.exact("locations", "biotag = ?", (a["sender_id"],), limit=50)
            for _, row in locs.tail(3).iterrows():
                ev.append({"source_type": "locations", "chunk_id": str(row.get("timestamp", "")), "why_it_matters": f"recent location {row.get('city')} at {row.get('timestamp')}", "strength": "exact_fact"})
            mismatch = geographic_mismatch_hint(a.get("location"), locs)
            state["features"]["geographic_mismatch_score"] = mismatch
        sem = self.retriever.semantic("locations", state["queries"]["semantic_query"], top_k=4)
        ev += [{"source_type": "locations", "chunk_id": s["chunk_id"], "why_it_matters": s["text"][:180], "strength": "weak_clue"} for s in sem]
        state["evidence"]["locations"] = ev
        return state

    def sms_retriever(self, state: InvestigationState) -> InvestigationState:
        sem = self.retriever.semantic("sms", state["queries"]["semantic_query"], top_k=8)
        ev = [{"source_type": "sms", "chunk_id": s["chunk_id"], "why_it_matters": s["text"][:220], "strength": "inferred_correlation"} for s in sem]
        state["features"]["comms_phishing_score"] = keyword_score([x.get("text", "") for x in sem], {"otp", "password", "reset", "urgent", "phishing"})
        state["features"]["legit_context_score"] = keyword_score([x.get("text", "") for x in sem], {"invoice", "subscription", "appointment", "salary", "rent"})
        state["evidence"]["sms"] = ev
        return state

    def mails_retriever(self, state: InvestigationState) -> InvestigationState:
        sem = self.retriever.semantic("mails", state["queries"]["semantic_query"], top_k=8)
        ev = [{"source_type": "mails", "chunk_id": s["chunk_id"], "why_it_matters": s["text"][:220], "strength": "inferred_correlation"} for s in sem]
        state["features"]["comms_phishing_score"] = max(state["features"].get("comms_phishing_score", 0), keyword_score([x.get("text", "") for x in sem], {"otp", "password", "reset", "urgent", "verify"}))
        state["evidence"]["mails"] = ev
        return state

    def audio_retriever(self, state: InvestigationState) -> InvestigationState:
        sem = self.retriever.semantic("audio", state["queries"]["semantic_query"], top_k=5)
        ev = [{"source_type": "audio", "chunk_id": s["chunk_id"], "why_it_matters": s["text"][:220], "strength": "weak_clue"} for s in sem]
        state["evidence"]["audio"] = ev
        return state

    def evidence_synthesis(self, state: InvestigationState) -> InvestigationState:
        all_ev = [x for arr in state["evidence"].values() for x in arr]
        seen: set[tuple[str, str]] = set()
        dedup = []
        for e in all_ev:
            key = (e["source_type"], e["chunk_id"])
            if key in seen:
                continue
            seen.add(key)
            dedup.append(e)

        fraud, legit = [], []
        for e in dedup:
            text = e["why_it_matters"].lower()
            if any(k in text for k in ["otp", "password", "urgent", "new recipient", "mismatch"]):
                fraud.append(e)
            else:
                legit.append(e)

        missing = [k for k, v in state["anchors"].items() if v in (None, "", "nan")]
        synth = {"evidence_for_legitimate": legit[:20], "evidence_for_fraud": fraud[:20], "uncertainties": [f"missing_anchor:{m}" for m in missing]}
        # optional llm refinement
        payload = {"features": state.get("features", {}), **synth}
        llm_out = self.llm.chat_json(self.model_fast, _read_prompt("synthesis_system.txt"), payload)
        if isinstance(llm_out, dict) and "evidence_for_legitimate" in llm_out:
            synth = llm_out
        state["synthesis"] = synth
        return state

    def fraud_judge(self, state: InvestigationState) -> InvestigationState:
        txid = str(state["anchors"].get("transaction_id"))
        feats = state.get("features", {})
        risk = min(1.0, 0.35 * feats.get("new_recipient_iban_score", 0) + 0.2 * feats.get("unusual_time_score", 0) + 0.2 * feats.get("unusual_amount_score", 0) + 0.15 * feats.get("geographic_mismatch_score", 0) + 0.2 * feats.get("comms_phishing_score", 0) - 0.15 * feats.get("legit_context_score", 0) - 0.1 * feats.get("prior_relationship_score", 0))
        risk = max(0.0, min(1.0, risk))
        default = {
            "transaction_id": txid,
            "label": "fraud" if risk >= 0.5 else "legitimate",
            "confidence": round(0.55 + abs(risk - 0.5), 3),
            "risk_score": round(risk, 3),
            "short_rationale": "Deterministic risk from transaction anomalies and comms context.",
            "key_reasons": [f"{k}={round(v,3)}" for k, v in sorted(feats.items())][:6],
            "evidence_used": (state["synthesis"].get("evidence_for_fraud", []) + state["synthesis"].get("evidence_for_legitimate", []))[:8],
            "missing_information": state["synthesis"].get("uncertainties", []),
        }

        llm_out = self.llm.chat_json(self.model_strong, _read_prompt("judge_system.txt"), {"anchors": state["anchors"], "features": feats, "synthesis": state["synthesis"], "default": default})
        decision = default
        if isinstance(llm_out, dict) and all(k in llm_out for k in ["transaction_id", "label", "confidence", "risk_score"]):
            decision = llm_out
        decision["transaction_id"] = txid
        decision["label"] = "fraud" if decision.get("label") == "fraud" else "legitimate"
        decision["confidence"] = float(max(0.0, min(1.0, decision.get("confidence", default["confidence"]))))
        decision["risk_score"] = float(max(0.0, min(1.0, decision.get("risk_score", default["risk_score"]))))
        state["decision"] = decision
        return state


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def keyword_score(texts: list[str], keywords: set[str]) -> float:
    joined = " ".join(texts).lower()
    hits = sum(1 for k in keywords if k in joined)
    return min(1.0, hits / max(len(keywords), 1))


def geographic_mismatch_hint(location: Any, locs: pd.DataFrame) -> float:
    if not location or locs.empty or "city" not in locs.columns:
        return 0.2
    city = str(location).lower()
    match = any(str(c).lower() == city for c in locs["city"].dropna().tolist())
    return 0.1 if match else 0.85


def compute_transaction_features(anchors: dict[str, Any], history: pd.DataFrame) -> dict[str, float]:
    features = {
        "new_recipient_iban_score": 0.5,
        "unusual_time_score": 0.3,
        "unusual_amount_score": 0.3,
        "burstiness_score": 0.2,
        "balance_inconsistency_score": 0.2,
        "prior_relationship_score": 0.1,
        "repeated_recipient_score": 0.1,
        "legit_context_score": 0.2,
        "comms_phishing_score": 0.2,
        "geographic_mismatch_score": 0.2,
    }
    if history.empty:
        features["new_recipient_iban_score"] = 0.9
        features["prior_relationship_score"] = 0.0
        return features

    rec = str(anchors.get("recipient_iban") or "")
    if rec:
        col = history.get("recipient_iban")
        if col is not None:
            seen = set(col.dropna().astype(str).tolist())
            features["new_recipient_iban_score"] = 0.9 if rec not in seen else 0.1
            features["repeated_recipient_score"] = 0.8 if rec in seen else 0.1
            features["prior_relationship_score"] = 0.8 if rec in seen else 0.1

    amt = _to_float(anchors.get("amount"))
    if amt is not None and "amount" in history.columns:
        vals = pd.to_numeric(history["amount"], errors="coerce").dropna()
        if not vals.empty:
            mean = float(vals.mean())
            std = float(vals.std() or 1.0)
            z = abs(amt - mean) / std
            features["unusual_amount_score"] = float(min(1.0, z / 3.0))

    ts = _parse_time(anchors.get("timestamp"))
    if ts and "timestamp" in history.columns:
        h = pd.to_datetime(history["timestamp"], errors="coerce", utc=True).dropna().dt.hour
        if len(h) > 3:
            features["unusual_time_score"] = 0.9 if ts.hour not in set(h.tolist()) else 0.2

    if "timestamp" in history.columns and ts:
        dts = pd.to_datetime(history["timestamp"], errors="coerce", utc=True).dropna().sort_values()
        if len(dts) > 2:
            recent = (dts >= (ts - timedelta(hours=1))).sum()
            features["burstiness_score"] = min(1.0, float(recent) / 5.0)

    return features


def _to_float(v: Any) -> float | None:
    try:
        return float(v)
    except Exception:
        return None
