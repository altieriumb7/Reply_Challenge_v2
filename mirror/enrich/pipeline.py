"""Metadata enrichment and identity linking."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd
from rapidfuzz import fuzz

from mirror.utils.io import read_json, write_json
from mirror.utils.text import ascii_key, extract_entities, parse_email_fields, parse_sms_fields


SOURCES = ["transactions", "users", "locations", "sms", "mails"]


def enrich_scenario(normalized_scenario_dir: Path, sqlite_path: Path) -> dict[str, int]:
    frames: dict[str, pd.DataFrame] = {}
    for src in SOURCES:
        p = normalized_scenario_dir / f"{src}.parquet"
        if p.exists():
            frames[src] = pd.read_parquet(p)

    if "mails" in frames:
        frames["mails"] = _enrich_mails(frames["mails"])
    if "sms" in frames:
        frames["sms"] = _enrich_sms(frames["sms"])
    if "users" in frames:
        frames["users"] = _enrich_users(frames["users"])
    if "transactions" in frames:
        frames["transactions"] = _enrich_transactions(frames["transactions"])
    if "locations" in frames:
        frames["locations"] = _enrich_locations(frames["locations"])

    for src, df in frames.items():
        df.to_parquet(normalized_scenario_dir / f"{src}.parquet", index=False)
        df.to_json(normalized_scenario_dir / f"{src}.jsonl", orient="records", lines=True, force_ascii=False)

    audio_df = pd.read_parquet(normalized_scenario_dir / "audio_transcriptions.parquet") if (normalized_scenario_dir / "audio_transcriptions.parquet").exists() else pd.DataFrame()
    links = generate_identity_links(frames, audio_df)
    if not links.empty:
        links.to_parquet(normalized_scenario_dir / "identity_links.parquet", index=False)
        links.to_json(normalized_scenario_dir / "identity_links.jsonl", orient="records", lines=True, force_ascii=False)

    _rewrite_sqlite(sqlite_path, frames, audio_df, links)
    _refresh_profile(normalized_scenario_dir)
    return {k: int(len(v)) for k, v in frames.items()} | {"identity_links": int(len(links))}


def _enrich_mails(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in df.to_dict(orient="records"):
        parsed = parse_email_fields(row)
        entities = extract_entities(" ".join(str(v) for v in parsed.values() if v is not None))
        rows.append(row | parsed | {f"entities_{k}": ";".join(v) for k, v in entities.items()})
    return pd.DataFrame(rows)


def _enrich_sms(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in df.to_dict(orient="records"):
        parsed = parse_sms_fields(row)
        entities = extract_entities(str(parsed.get("sms_body", "")))
        rows.append(row | parsed | {f"entities_{k}": ";".join(v) for k, v in entities.items()})
    return pd.DataFrame(rows)


def _enrich_users(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["full_name"] = df.get("name", pd.Series([None] * len(df)))
    df["full_name_normalized"] = df["full_name"].fillna("").map(ascii_key)
    df["city"] = df.get("city", df.get("residence", pd.Series([None] * len(df))))
    return df


def _enrich_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    timestamp_col = df.get("timestamp", pd.Series([None] * len(df))).astype("string")
    dt = pd.to_datetime(timestamp_col, errors="coerce", utc=True)
    df["sender_iban"] = df.get("sender_iban", df.get("iban", pd.Series([None] * len(df))))
    df["recipient_iban"] = df.get("recipient_iban", pd.Series([None] * len(df)))
    df["amount"] = df.get("amount", pd.Series([None] * len(df)))
    df["transaction_type"] = df.get("transaction_type", pd.Series([None] * len(df)))
    df["payment_method"] = df.get("payment_method", pd.Series([None] * len(df)))
    df["location"] = df.get("location", df.get("city", pd.Series([None] * len(df))))
    df["description"] = df.get("description", pd.Series([None] * len(df)))
    df["date"] = dt.dt.strftime("%Y-%m-%d")
    df["hour"] = dt.dt.hour
    df["city_guess"] = df.get("city", pd.Series([None] * len(df)))
    return df


def _enrich_locations(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df.get("timestamp", pd.Series([None] * len(df))), errors="coerce", utc=True)
    df["date"] = dt.dt.strftime("%Y-%m-%d")
    df["hour"] = dt.dt.hour
    return df


def generate_identity_links(frames: dict[str, pd.DataFrame], audio_df: pd.DataFrame) -> pd.DataFrame:
    links: list[dict[str, Any]] = []
    users = frames.get("users", pd.DataFrame())
    tx = frames.get("transactions", pd.DataFrame())
    mails = frames.get("mails", pd.DataFrame())
    locations = frames.get("locations", pd.DataFrame())

    if not users.empty:
        for _, u in users.iterrows():
            u_id = str(u.get("user_id") or u.get("id") or u.get("full_name"))
            u_name = str(u.get("full_name") or "")
            u_name_norm = str(u.get("full_name_normalized") or ascii_key(u_name))
            u_iban = str(u.get("iban") or "")

            if not tx.empty and u_iban:
                matches = tx[(tx.get("sender_iban", "") == u_iban) | (tx.get("recipient_iban", "") == u_iban)]
                for idx in matches.index:
                    links.append(_link("user", u_id, "transaction", str(matches.loc[idx].get("transaction_id", idx)), "iban_exact", 1.0, u_iban))

            if not audio_df.empty:
                for aidx, arow in audio_df.iterrows():
                    score = fuzz.ratio(u_name_norm, str(arow.get("recipient_name_normalized", ""))) / 100
                    if score >= 0.7:
                        links.append(_link("user", u_id, "audio", str(arow.get("audio_file", aidx)), "audio_recipient_name", float(score), f"{u_name}~{arow.get('recipient_name')}"))

            if not mails.empty:
                for midx, mrow in mails.iterrows():
                    hay = " ".join(str(mrow.get(k, "")) for k in ["from", "to", "subject"]).lower()
                    if u_name and u_name.lower() in hay:
                        links.append(_link("user", u_id, "mail", str(midx), "mail_display_name", 0.85, u_name))

            if not locations.empty:
                city = str(u.get("city") or "").lower()
                if city:
                    for lidx, lrow in locations.iterrows():
                        if city and city == str(lrow.get("city", "")).lower():
                            links.append(_link("user", u_id, "location", str(lidx), "city_match", 0.75, city))
    return pd.DataFrame(links)


def _link(left_t: str, left_id: str, right_t: str, right_id: str, link_type: str, conf: float, ev: str) -> dict[str, Any]:
    return {
        "left_entity_type": left_t,
        "left_entity_id": left_id,
        "right_entity_type": right_t,
        "right_entity_id": right_id,
        "link_type": link_type,
        "confidence": conf,
        "evidence": ev,
    }


def _rewrite_sqlite(path: Path, frames: dict[str, pd.DataFrame], audio_df: pd.DataFrame, links: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        for table, df in frames.items():
            df.to_sql(table, conn, index=False, if_exists="replace")
        if not audio_df.empty:
            audio_df.to_sql("audio_transcriptions", conn, index=False, if_exists="replace")
        if not links.empty:
            links.to_sql("identity_links", conn, index=False, if_exists="replace")
        conn.commit()


def _refresh_profile(normalized_scenario_dir: Path) -> None:
    profile_path = normalized_scenario_dir / "dataset_profile.json"
    profile = read_json(profile_path) if profile_path.exists() else {"counts": {}, "columns": {}}
    for src in SOURCES:
        p = normalized_scenario_dir / f"{src}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            profile.setdefault("counts", {})[src] = int(len(df))
            profile.setdefault("columns", {})[src] = list(df.columns)
    if (normalized_scenario_dir / "audio_transcriptions.parquet").exists():
        adf = pd.read_parquet(normalized_scenario_dir / "audio_transcriptions.parquet")
        profile.setdefault("counts", {})["audio"] = int(len(adf))
        profile.setdefault("columns", {})["audio"] = list(adf.columns)
    if (normalized_scenario_dir / "identity_links.parquet").exists():
        ldf = pd.read_parquet(normalized_scenario_dir / "identity_links.parquet")
        profile.setdefault("counts", {})["identity_links"] = int(len(ldf))
        profile.setdefault("columns", {})["identity_links"] = list(ldf.columns)
    write_json(profile_path, profile)
