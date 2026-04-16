from __future__ import annotations

from pathlib import Path
import sqlite3

from mirror.ingest.extract import discover_scenario_dirs, discover_zip_files, extract_archive, stage_folder_scenarios
from mirror.normalize.pipeline import normalize_scenario


def test_zip_discovery_and_extraction(sample_zip: Path, tmp_path: Path) -> None:
    found = discover_zip_files(sample_zip.parent)
    assert sample_zip in found

    raw_root = tmp_path / "raw"
    result = extract_archive(sample_zip, raw_root)
    assert result.extracted_path.exists()


def test_ignores_junk_files(sample_zip: Path, tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    extract_archive(sample_zip, raw_root)
    scenario_root = raw_root / "sample" / "Deus Ex - train"
    assert not (scenario_root / ".DS_Store").exists()
    assert not (scenario_root / "._transactions.csv").exists()


def test_normalization_and_sqlite_unicode(sample_zip: Path, tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    extract_archive(sample_zip, raw_root)
    scenario_dir = discover_scenario_dirs(raw_root)[0]
    out = normalize_scenario(scenario_dir, tmp_path / "normalized", tmp_path / "sqlite")

    manifest = out["output_dir"] / "manifest.json"
    assert manifest.exists()

    db = tmp_path / "sqlite" / f"{out['slug']}.sqlite"
    with sqlite3.connect(db) as conn:
        names = conn.execute("SELECT name FROM users").fetchall()
    assert "Jörg" in names[0][0]


def test_direct_folder_staging(tmp_path: Path) -> None:
    src = tmp_path / "data" / "Deus Ex - train"
    src.mkdir(parents=True)
    for name, content in {
        "transactions.csv": "transaction_id\n1\n",
        "users.json": "[]",
        "locations.json": "[]",
        "sms.json": "[]",
        "mails.json": "[]",
    }.items():
        (src / name).write_text(content, encoding="utf-8")

    raw = tmp_path / "raw"
    copied = stage_folder_scenarios(tmp_path / "data", raw)
    assert len(copied) == 1
    assert (copied[0] / "transactions.csv").exists()
