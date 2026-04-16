from __future__ import annotations

from pathlib import Path

import pandas as pd

from mirror.audio.transcribe import parse_audio_filename, transcribe_scenario_audio
from mirror.enrich.pipeline import enrich_scenario, generate_identity_links
from mirror.ingest.extract import discover_scenario_dirs, extract_archive
from mirror.normalize.pipeline import normalize_scenario


class FakeTranscriber:
    model_name = "fake"
    calls = 0

    def transcribe(self, path: Path) -> dict:
        self.calls += 1
        return {"transcription": f"hello {path.name}", "language": "en", "duration_seconds": 1.2, "segments": []}


def test_audio_filename_parsing() -> None:
    parsed = parse_audio_filename("20871105_005758-guido_do\u0308hn.mp3")
    assert parsed.timestamp == "2087-11-05 00:57:58"
    assert parsed.recipient_name == "guido do\u0308hn"
    assert parsed.recipient_name_normalized == "guido_dohn"


def test_transcription_cache_behavior(sample_zip: Path, tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    extract_archive(sample_zip, raw_root)
    scenario_dir = discover_scenario_dirs(raw_root)[0]
    slug = "deus_ex_train"
    transcriber = FakeTranscriber()
    out_dir = tmp_path / "normalized" / slug

    df1 = transcribe_scenario_audio(slug, scenario_dir, out_dir, tmp_path / "transcripts", transcriber)
    df2 = transcribe_scenario_audio(slug, scenario_dir, out_dir, tmp_path / "transcripts", transcriber)
    assert len(df1) == 1
    assert len(df2) == 1
    assert transcriber.calls == 1


def test_entity_extraction_and_identity_links(sample_zip: Path, tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    extract_archive(sample_zip, raw_root)
    scenario_dir = discover_scenario_dirs(raw_root)[0]
    out = normalize_scenario(scenario_dir, tmp_path / "normalized", tmp_path / "sqlite")

    adf = pd.DataFrame([
        {
            "audio_file": "20871105_005758-guido_do\u0308hn.mp3",
            "source_path": "x",
            "scenario": out["slug"],
            "parsed_timestamp": "2087-11-05 00:57:58",
            "recipient_name": "Jörg Döhn",
            "recipient_name_normalized": "jorg_dohn",
            "transcription": "urgent account reset",
            "language": "en",
            "transcription_model": "fake",
            "duration_seconds": 1.0,
            "checksum": "abc",
        }
    ])
    adf.to_parquet(out["output_dir"] / "audio_transcriptions.parquet", index=False)

    result = enrich_scenario(out["output_dir"], tmp_path / "sqlite" / f"{out['slug']}.sqlite")
    assert result["identity_links"] >= 1

    mails = pd.read_parquet(out["output_dir"] / "mails.parquet")
    assert "entities_ibans" in mails.columns
    assert mails.loc[0, "entities_ibans"]

    links = pd.read_parquet(out["output_dir"] / "identity_links.parquet")
    assert len(links) >= 1


def test_generate_identity_links_basic() -> None:
    frames = {
        "users": pd.DataFrame([{"user_id": "u1", "full_name": "Ana María", "full_name_normalized": "ana_maria", "iban": "DE12", "city": "Berlin"}]),
        "transactions": pd.DataFrame([{"transaction_id": "t1", "sender_iban": "DE12", "recipient_iban": "X"}]),
        "mails": pd.DataFrame([{"from": "Ana María <ana@example.com>", "to": "x", "subject": "hello"}]),
        "locations": pd.DataFrame([{"city": "Berlin"}]),
    }
    audio = pd.DataFrame([{"audio_file": "a.mp3", "recipient_name": "Ana Maria", "recipient_name_normalized": "ana_maria"}])
    links = generate_identity_links(frames, audio)
    assert not links.empty
