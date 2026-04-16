"""Audio transcription with filename parsing and caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd

from mirror.utils.io import slugify
from mirror.utils.text import ascii_key

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ParsedAudioName:
    timestamp: str | None
    recipient_name: str
    recipient_name_normalized: str


def parse_audio_filename(filename: str) -> ParsedAudioName:
    """Parse audio filename like 20871105_005758-guido_döhn.mp3."""
    stem = Path(filename).stem
    date_part, sep, right = stem.partition("-")
    recipient = right.replace("_", " ").strip() if sep else stem.replace("_", " ").strip()
    timestamp = None
    if "_" in date_part and len(date_part.split("_")) == 2:
        day, time = date_part.split("_", 1)
        try:
            timestamp = datetime.strptime(f"{day}{time}", "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            timestamp = None
    return ParsedAudioName(timestamp=timestamp, recipient_name=recipient, recipient_name_normalized=ascii_key(recipient))


def file_checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class WhisperTranscriber:
    """Thin wrapper around faster-whisper with CPU fallback."""

    def __init__(self, model_name: str, device: str = "auto", compute_type: str = "int8") -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._lock = Lock()

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel

            device = "cpu" if self.device == "auto" else self.device
            try:
                self._model = WhisperModel(self.model_name, device=device, compute_type=self.compute_type)
            except Exception:  # noqa: BLE001
                self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            return self._model

    def transcribe(self, path: Path) -> dict[str, Any]:
        model = self._ensure_model()
        segments, info = model.transcribe(str(path))
        segs = list(segments)
        text = " ".join((s.text or "").strip() for s in segs).strip()
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        return {
            "transcription": text,
            "language": getattr(info, "language", None),
            "duration_seconds": duration,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in segs],
        }


def transcribe_scenario_audio(
    scenario_slug: str,
    raw_scenario_dir: Path,
    normalized_scenario_dir: Path,
    transcripts_root: Path,
    transcriber: WhisperTranscriber,
    max_workers: int = 4,
) -> pd.DataFrame:
    """Transcribe scenario audio files with checksum cache and persist outputs."""
    audio_dir = raw_scenario_dir / "audio"
    if not audio_dir.exists():
        return pd.DataFrame()

    transcripts_dir = transcripts_root / scenario_slug
    transcripts_dir.mkdir(parents=True, exist_ok=True)
    mp3_files = sorted(audio_dir.glob("*.mp3"))
    if not mp3_files:
        return pd.DataFrame()

    def _handle(mp3: Path) -> dict[str, Any]:
        checksum = file_checksum(mp3)
        parsed = parse_audio_filename(mp3.name)
        cache_file = transcripts_dir / f"{mp3.stem}.json"
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if payload.get("checksum") == checksum:
                trans = payload
            else:
                trans = _run_transcription(mp3, checksum, parsed, transcriber)
                cache_file.write_text(json.dumps(trans, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            trans = _run_transcription(mp3, checksum, parsed, transcriber)
            cache_file.write_text(json.dumps(trans, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "audio_file": mp3.name,
            "source_path": str(mp3),
            "scenario": scenario_slug,
            "parsed_timestamp": parsed.timestamp,
            "recipient_name": parsed.recipient_name,
            "recipient_name_normalized": parsed.recipient_name_normalized,
            "transcription": trans.get("transcription", ""),
            "language": trans.get("language"),
            "transcription_model": trans.get("model", transcriber.model_name),
            "duration_seconds": trans.get("duration_seconds"),
            "checksum": checksum,
        }

    rows: list[dict[str, Any]] = []
    workers = max(1, min(max_workers, len(mp3_files)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_handle, p) for p in mp3_files]
        for f in as_completed(futures):
            rows.append(f.result())

    df = pd.DataFrame(sorted(rows, key=lambda x: x["audio_file"]))
    normalized_scenario_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(normalized_scenario_dir / "audio_transcriptions.csv", index=False)
    df.to_parquet(normalized_scenario_dir / "audio_transcriptions.parquet", index=False)
    return df


def _run_transcription(mp3: Path, checksum: str, parsed: ParsedAudioName, transcriber: WhisperTranscriber) -> dict[str, Any]:
    result = transcriber.transcribe(mp3)
    result.update(
        {
            "audio_file": mp3.name,
            "checksum": checksum,
            "parsed_timestamp": parsed.timestamp,
            "recipient_name": parsed.recipient_name,
            "recipient_name_normalized": parsed.recipient_name_normalized,
            "model": transcriber.model_name,
        }
    )
    return result


def discover_raw_scenarios(raw_root: Path) -> dict[str, Path]:
    scenarios: dict[str, Path] = {}
    for path in raw_root.glob("*/*"):
        if path.is_dir():
            scenarios[slugify(path.name)] = path
    return scenarios
