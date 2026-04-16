from __future__ import annotations

from pathlib import Path

import pandas as pd

from mirror.investigation.pipeline import export_submission, run_investigations
from mirror.investigation.schemas import FraudDecision


def _prepare_minimal_workdir(tmp_path: Path) -> tuple[Path, str]:
    scenario = "deus_ex_train"
    nroot = tmp_path / "data" / "normalized" / scenario
    nroot.mkdir(parents=True, exist_ok=True)

    tx = pd.DataFrame([
        {
            "transaction_id": "t1",
            "sender_id": "u1",
            "recipient_id": "u2",
            "sender_iban": "DE111",
            "recipient_iban": "DE999",
            "timestamp": "2026-01-01T10:00:00Z",
            "amount": 9999,
            "location": "Berlin",
            "transaction_type": "transfer",
            "payment_method": "bank",
            "description": "urgent reset",
        },
        {
            "transaction_id": "t2",
            "sender_id": "u1",
            "recipient_id": "",
            "sender_iban": "DE111",
            "recipient_iban": "",
            "timestamp": "",
            "amount": 5,
            "location": "",
            "transaction_type": "card",
            "payment_method": "pos",
            "description": "coffee",
        },
    ])
    tx.to_parquet(nroot / "transactions.parquet", index=False)

    users = pd.DataFrame([{"user_id": "u1", "name": "Jörg", "salary": 40000, "residence": "Berlin", "iban": "DE111"}])
    users.to_parquet(nroot / "users.parquet", index=False)
    users.to_json(nroot / "users.jsonl", orient="records", lines=True)

    for src in ["locations", "sms", "mails"]:
        pd.DataFrame([]).to_parquet(nroot / f"{src}.parquet", index=False)
        (nroot / f"{src}.jsonl").write_text("", encoding="utf-8")

    manifest = {
        "scenario": "Deus Ex - train",
        "slug": scenario,
        "sources": {s: {"rows": int(len(pd.read_parquet(nroot / f"{s}.parquet"))), "parquet": str(nroot / f"{s}.parquet"), "jsonl": str(nroot / f"{s}.jsonl")} for s in ["transactions", "users", "locations", "sms", "mails"]},
    }
    (nroot / "manifest.json").write_text(__import__("json").dumps(manifest), encoding="utf-8")

    sqlroot = tmp_path / "artifacts" / "sqlite"
    sqlroot.mkdir(parents=True, exist_ok=True)
    import sqlite3
    with sqlite3.connect(sqlroot / f"{scenario}.sqlite") as conn:
        tx.to_sql("transactions", conn, if_exists="replace", index=False)
        users.to_sql("users", conn, if_exists="replace", index=False)
    return tmp_path, scenario


def test_end_to_end_investigation_and_schema(tmp_path: Path, monkeypatch) -> None:
    workdir, scenario = _prepare_minimal_workdir(tmp_path)
    monkeypatch.setenv("MODEL_FAST", "")
    monkeypatch.setenv("MODEL_STRONG", "")
    pred = run_investigations(workdir, scenario, limit=1)
    assert len(pred) == 1

    inv_json = workdir / "artifacts" / "investigations" / scenario / "t1.json"
    data = __import__("json").loads(inv_json.read_text(encoding="utf-8"))
    FraudDecision(**data["decision"])


def test_export_submission_format(tmp_path: Path, monkeypatch) -> None:
    workdir, scenario = _prepare_minimal_workdir(tmp_path)
    monkeypatch.setenv("MODEL_FAST", "")
    monkeypatch.setenv("MODEL_STRONG", "")
    run_investigations(workdir, scenario)
    out = workdir / "submission.txt"
    summary = export_submission(workdir, scenario, threshold=0.6, output=out)
    text = out.read_text(encoding="ascii")
    assert text.endswith("\n")
    assert summary["selected"] >= 1


def test_graceful_missing_audio_collection_and_blank_fields(tmp_path: Path, monkeypatch) -> None:
    workdir, scenario = _prepare_minimal_workdir(tmp_path)
    monkeypatch.setenv("MODEL_FAST", "")
    monkeypatch.setenv("MODEL_STRONG", "")
    pred = run_investigations(workdir, scenario)
    assert set(pred.columns) >= {"transaction_id", "predicted_label", "risk_score"}
