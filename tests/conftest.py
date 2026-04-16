from __future__ import annotations

from pathlib import Path
import zipfile

import pandas as pd
import pytest


def _scenario_payload() -> dict[str, str]:
    return {
        "transactions.csv": "transaction_id,sender_id,recipient_id,iban,timestamp,city,amount\n"
        "t1,u1,u2,DE111,2026-01-01T10:00:00Z,Berlin,10.5\n",
        "users.json": '[{"user_id":"u1","name":"Jörg Döhn","birth_year":1988,"salary":50000,"job":"Engineer","iban":"DE111","residence":"München","description":"Über analyst"}]',
        "locations.json": '[{"biotag":"u1","timestamp":"2026-01-01T10:00:00Z","city":"München","lat":48.1,"lng":11.5}]',
        "sms.json": '[{"sender_id":"u1","recipient_id":"u2","sms":"from:u1 to:u2 date:2026-01-01 body:OTP 1234 reset account at https://bank.example"}]',
        "mails.json": '[{"from":"a@example.com","to":"b@example.com","subject":"Hi","date":"2026-01-01","body":"<html><body><h1>Grüße</h1><p>Pay €20 to DE44500105175407324931 urgently</p></body></html>"}]',
    }


@pytest.fixture()
def sample_zip(tmp_path: Path) -> Path:
    zpath = tmp_path / "sample.zip"
    root = "Deus Ex - train"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(f"{root}/.DS_Store", "junk")
        zf.writestr(f"{root}/__MACOSX/foo", "junk")
        zf.writestr(f"{root}/._transactions.csv", "junk")
        zf.writestr(f"{root}/audio/20871105_005758-guido_do\u0308hn.mp3", b"fake-mp3")
        for name, content in _scenario_payload().items():
            zf.writestr(f"{root}/{name}", content)
    return zpath


@pytest.fixture()
def normalized_df(tmp_path: Path) -> Path:
    p = tmp_path / "transactions.parquet"
    pd.DataFrame([
        {"transaction_id": "t1", "sender_id": "u1", "recipient_id": "u2", "iban": "DE111", "city": "München", "timestamp": "2026-01-01"}
    ]).to_parquet(p, index=False)
    return p
