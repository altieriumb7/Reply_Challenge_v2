"""Text parsing and entity extraction helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from bs4 import BeautifulSoup

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?Z?)?\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
MONEY_RE = re.compile(r"(?:€|\$|£)\s?\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s?(?:EUR|USD|GBP)\b", re.IGNORECASE)

URGENCY_TERMS = {"urgent", "asap", "immediately", "security", "verify", "suspicious", "blocked"}
PHISHING_TERMS = {"otp", "account", "card", "password", "reset", "phishing", "token", "pin"}
CITY_HINTS = {
    "berlin", "munich", "münchen", "paris", "london", "rome", "madrid", "vienna", "zurich", "amsterdam"
}


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def ascii_key(text: str) -> str:
    raw = unicodedata.normalize("NFKD", text or "")
    no_marks = "".join(ch for ch in raw if not unicodedata.combining(ch))
    key = re.sub(r"[^\w\s-]", "", no_marks.lower())
    return re.sub(r"[-\s]+", "_", key).strip("_")


def html_to_text(content: str) -> str:
    soup = BeautifulSoup(content or "", "lxml")
    return normalize_whitespace(soup.get_text(" ", strip=True))


def parse_email_fields(record: dict[str, Any]) -> dict[str, Any]:
    body = record.get("body", "")
    return {
        "from": record.get("from") or record.get("sender"),
        "to": record.get("to") or record.get("recipient"),
        "subject": record.get("subject"),
        "date": record.get("date") or record.get("timestamp"),
        "body_text": html_to_text(str(body)),
    }


def parse_sms_fields(record: dict[str, Any]) -> dict[str, Any]:
    blob = str(record.get("sms", ""))
    from_match = re.search(r"(?:from|sender)[:=]\s*([^;|\n]+)", blob, flags=re.IGNORECASE)
    to_match = re.search(r"(?:to|recipient)[:=]\s*([^;|\n]+)", blob, flags=re.IGNORECASE)
    date_match = re.search(r"(?:date|time|timestamp)[:=]\s*([^;|\n]+)", blob, flags=re.IGNORECASE)
    body_match = re.search(r"(?:body|msg|message)[:=]\s*(.+)$", blob, flags=re.IGNORECASE)
    return {
        "sms_from": (from_match.group(1).strip() if from_match else record.get("sender_id")),
        "sms_to": (to_match.group(1).strip() if to_match else record.get("recipient_id")),
        "sms_date": (date_match.group(1).strip() if date_match else record.get("date")),
        "sms_body": (body_match.group(1).strip() if body_match else blob),
    }


def extract_entities(text: str) -> dict[str, list[str]]:
    clean = text or ""
    lower = clean.lower()
    locations = sorted({term for term in CITY_HINTS if term in lower})
    urgency = sorted({term for term in URGENCY_TERMS if term in lower})
    phishing = sorted({term for term in PHISHING_TERMS if term in lower})
    return {
        "emails": sorted(set(EMAIL_RE.findall(clean))),
        "urls": sorted(set(URL_RE.findall(clean))),
        "dates": sorted(set(DATE_RE.findall(clean))),
        "ibans": sorted(set(IBAN_RE.findall(clean))),
        "money_amounts": sorted(set(MONEY_RE.findall(clean))),
        "locations": locations,
        "urgency_keywords": urgency,
        "security_keywords": phishing,
    }
