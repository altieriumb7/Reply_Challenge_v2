"""Investigation execution and prediction/export utilities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from mirror.config.settings import Settings
from mirror.investigation.graph import FraudInvestigationGraph
from mirror.investigation.retrieval import HybridRetriever
from mirror.investigation.schemas import InvestigationRecord
from mirror.llm.client import LLMClient
from mirror.llm.tracing import TraceHelper
from mirror.utils.io import write_json


def run_investigations(workdir: Path, scenario_slug: str, limit: int | None = None, max_workers: int | None = None) -> pd.DataFrame:
    settings = Settings()
    sqlite_path = workdir / "artifacts" / "sqlite" / f"{scenario_slug}.sqlite"
    tx_path = workdir / "data" / "normalized" / scenario_slug / "transactions.parquet"
    tx = pd.read_parquet(tx_path)
    if limit:
        tx = tx.head(limit)

    inv_dir = workdir / "artifacts" / "investigations" / scenario_slug
    pred_dir = workdir / "artifacts" / "predictions" / scenario_slug
    inv_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    tracer = TraceHelper(settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host)
    workers = max_workers or settings.max_workers

    def _investigate_one(rec: dict) -> dict:
        retriever = HybridRetriever(sqlite_path, workdir / "artifacts" / "chroma", settings.embedding_model, scenario_slug)
        llm = LLMClient(api_key=settings.openrouter_api_key)
        graph = FraudInvestigationGraph(retriever, llm, settings.model_fast, settings.model_strong, tracer)
        result: InvestigationRecord = graph.invoke(rec)
        rid = str(result.transaction_id)
        write_json(inv_dir / f"{rid}.json", result.model_dump())
        (inv_dir / f"{rid}.md").write_text(_to_markdown(result), encoding="utf-8")
        return {
            "transaction_id": rid,
            "predicted_label": result.decision.label,
            "risk_score": result.decision.risk_score,
            "confidence": result.decision.confidence,
            "short_rationale": result.decision.short_rationale,
        }

    rows: list[dict] = []
    records = tx.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(records) or 1))) as ex:
        futures = [ex.submit(_investigate_one, rec) for rec in records]
        for f in as_completed(futures):
            rows.append(f.result())

    pred_df = pd.DataFrame(sorted(rows, key=lambda r: r["transaction_id"]))
    pred_df.to_csv(pred_dir / "predictions.csv", index=False)
    pred_df.to_json(pred_dir / "predictions.jsonl", orient="records", lines=True, force_ascii=True)
    return pred_df


def predict_from_artifacts(workdir: Path, scenario_slug: str) -> pd.DataFrame:
    p = workdir / "artifacts" / "predictions" / scenario_slug / "predictions.csv"
    if not p.exists():
        return run_investigations(workdir, scenario_slug)
    return pd.read_csv(p)


def calibrated_threshold(pred_df: pd.DataFrame, quantile: float = 0.9) -> float:
    if pred_df.empty:
        return 0.5
    q = float(pred_df["risk_score"].quantile(quantile))
    return max(0.1, min(0.95, q))


def export_submission(workdir: Path, scenario_slug: str, threshold: float, output: Path) -> dict[str, int]:
    pred = predict_from_artifacts(workdir, scenario_slug)
    tx_total = len(pd.read_parquet(workdir / "data" / "normalized" / scenario_slug / "transactions.parquet"))
    picked = pred[(pred["predicted_label"] == "fraud") | (pred["risk_score"] >= threshold)]
    ids = [str(x) for x in picked["transaction_id"].tolist()]
    if not ids:
        raise ValueError("Submission would be empty; lower threshold or investigate first")
    if len(ids) >= tx_total:
        raise ValueError("Submission selects all transactions; raise threshold")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(ids) + "\n", encoding="ascii", errors="ignore")
    return {"selected": len(ids), "total": int(tx_total)}


def _to_markdown(record: InvestigationRecord) -> str:
    d = record.decision
    lines = [
        f"# Transaction {record.transaction_id}",
        "",
        f"- Label: **{d.label}**",
        f"- Risk score: **{d.risk_score:.3f}**",
        f"- Confidence: **{d.confidence:.3f}**",
        f"- Rationale: {d.short_rationale}",
        "",
        "## Key reasons",
    ]
    lines.extend([f"- {x}" for x in d.key_reasons])
    lines.append("\n## Missing information")
    lines.extend([f"- {x}" for x in d.missing_information])
    return "\n".join(lines)
