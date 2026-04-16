"""Typer CLI entrypoint."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from pathlib import Path
import shutil

import typer
from rich.console import Console
from rich.table import Table

from mirror.audio.transcribe import WhisperTranscriber, discover_raw_scenarios, transcribe_scenario_audio
from mirror.config.settings import Settings, ensure_workdir_structure, optional_scenarios_filter
from mirror.enrich.pipeline import enrich_scenario
from mirror.ingest.extract import discover_scenario_dirs, extract_all, stage_folder_scenarios
from mirror.investigation.pipeline import calibrated_threshold, export_submission, predict_from_artifacts, run_investigations
from mirror.normalize.pipeline import load_normalized_scenarios, normalize_scenario
from mirror.utils.io import read_json
from mirror.utils.logging import setup_logging
from mirror.vectordb.builder import build_indexes
from mirror.vectordb.chroma_store import ChromaStore

app = typer.Typer(help="Reply Mirror fraud investigation data pipeline")
console = Console()
LOGGER = logging.getLogger(__name__)


def _parallel(items: list, fn, workers: int) -> list:
    if not items:
        return []
    out = []
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items)))) as ex:
        futures = [ex.submit(fn, item) for item in items]
        for f in as_completed(futures):
            out.append(f.result())
    return out


@app.command("ingest")
def ingest(data_path: Path = typer.Option(..., exists=True), workdir: Path = typer.Option(...), workers: int | None = typer.Option(None)) -> None:
    """Extract challenge archives and build normalized + sqlite stores."""
    setup_logging()
    settings = Settings()
    paths = ensure_workdir_structure(workdir)
    extracted = extract_all(data_path, paths["raw"])
    staged = stage_folder_scenarios(data_path, paths["raw"])
    if not extracted and not staged:
        raise typer.BadParameter(f"No zip archives or scenario folders found under {data_path}")

    scenarios = discover_scenario_dirs(paths["raw"])
    if not scenarios:
        raise typer.BadParameter("No valid scenario folders discovered after extraction/staging")

    _parallel(scenarios, lambda scenario_dir: normalize_scenario(scenario_dir, paths["normalized"], paths["sqlite"]), workers or settings.max_workers)
    console.print(f"Ingest completed for {len(scenarios)} scenario(s)")


@app.command("transcribe-audio")
def transcribe_audio(workdir: Path = typer.Option(...), scenario: str | None = typer.Option(None), workers: int | None = typer.Option(None)) -> None:
    """Transcribe optional audio files into normalized per-scenario outputs."""
    setup_logging()
    settings = Settings()
    paths = ensure_workdir_structure(workdir)

    raw_scenarios = discover_raw_scenarios(paths["raw"])
    selected = optional_scenarios_filter(raw_scenarios.keys(), scenario)

    transcriber = WhisperTranscriber(
        model_name=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )

    def _run(slug: str):
        return transcribe_scenario_audio(
            scenario_slug=slug,
            raw_scenario_dir=raw_scenarios[slug],
            normalized_scenario_dir=paths["normalized"] / slug,
            transcripts_root=paths["transcripts"],
            transcriber=transcriber,
            max_workers=workers or settings.max_workers,
        )

    dfs = _parallel(selected, _run, workers or settings.max_workers)
    done = sum(1 for df in dfs if not df.empty)
    console.print(f"Transcribed audio for {done} scenario(s)")


@app.command("enrich")
def enrich(workdir: Path = typer.Option(...), scenario: str | None = typer.Option(None), workers: int | None = typer.Option(None)) -> None:
    """Enrich normalized data with entities and identity links."""
    setup_logging()
    settings = Settings()
    paths = ensure_workdir_structure(workdir)
    scenario_dirs = load_normalized_scenarios(paths["normalized"])
    selected = optional_scenarios_filter([p.name for p in scenario_dirs], scenario)
    _parallel(selected, lambda slug: enrich_scenario(paths["normalized"] / slug, paths["sqlite"] / f"{slug}.sqlite"), workers or settings.max_workers)
    console.print(f"Enriched {len(selected)} scenario(s)")


@app.command("build-indexes")
def build_indexes_cmd(workdir: Path = typer.Option(...), scenario: str | None = typer.Option(None), workers: int | None = typer.Option(None)) -> None:
    """Build Chroma collections per source type for each scenario."""
    setup_logging()
    settings = Settings()
    settings.validate_required_env()
    paths = ensure_workdir_structure(workdir)
    scenario_dirs = load_normalized_scenarios(paths["normalized"])
    selected = optional_scenarios_filter([p.name for p in scenario_dirs], scenario)

    _parallel(selected, lambda scenario_slug: build_indexes(paths["normalized"] / scenario_slug, paths["chroma"], settings.embedding_model, max_workers=workers or settings.max_workers), workers or settings.max_workers)
    console.print(f"Indexed {len(selected)} scenario(s)")


@app.command("rebuild-indexes")
def rebuild_indexes(workdir: Path = typer.Option(...), scenario: str | None = typer.Option(None), workers: int | None = typer.Option(None)) -> None:
    """Rebuild indexes from scratch by deleting existing collections first."""
    setup_logging()
    paths = ensure_workdir_structure(workdir)
    if scenario is None and paths["chroma"].exists():
        shutil.rmtree(paths["chroma"])
        paths["chroma"].mkdir(parents=True, exist_ok=True)
    else:
        store = ChromaStore(paths["chroma"])
        if scenario:
            for source in ["transactions", "users", "locations", "sms", "mails", "audio"]:
                name = f"{scenario}__{source}"
                if store.has_collection(name):
                    store.client.delete_collection(name)
    build_indexes_cmd(workdir=workdir, scenario=scenario, workers=workers)


@app.command("profile")
def profile(workdir: Path = typer.Option(...), scenario: str | None = typer.Option(None)) -> None:
    """Print dataset and index status."""
    setup_logging(logging.WARNING)
    paths = ensure_workdir_structure(workdir)
    scenario_dirs = load_normalized_scenarios(paths["normalized"])
    selected = optional_scenarios_filter([p.name for p in scenario_dirs], scenario)

    table = Table(title="Mirror Dataset Profile")
    table.add_column("Scenario")
    table.add_column("Source")
    table.add_column("Rows", justify="right")
    table.add_column("Indexed")
    store = ChromaStore(paths["chroma"])

    for scenario_slug in selected:
        manifest = read_json(paths["normalized"] / scenario_slug / "manifest.json")
        for source_type, source_info in manifest["sources"].items():
            cname = f"{scenario_slug}__{source_type}"
            table.add_row(scenario_slug, source_type, str(source_info["rows"]), "yes" if store.has_collection(cname) else "no")
        ap = paths["normalized"] / scenario_slug / "audio_transcriptions.parquet"
        if ap.exists():
            import pandas as pd

            rows = len(pd.read_parquet(ap))
            cname = f"{scenario_slug}__audio"
            table.add_row(scenario_slug, "audio", str(rows), "yes" if store.has_collection(cname) else "no")

    console.print(table)


@app.command("investigate")
def investigate(workdir: Path = typer.Option(...), scenario: str = typer.Option(...), limit: int | None = typer.Option(None), workers: int | None = typer.Option(None)) -> None:
    """Run agent-based investigations for transactions in a scenario."""
    setup_logging()
    pred = run_investigations(workdir, scenario, limit=limit, max_workers=workers)
    console.print(f"Investigated {len(pred)} transaction(s) for {scenario}")


@app.command("predict")
def predict(workdir: Path = typer.Option(...), scenario: str = typer.Option(...), calibrate_quantile: float | None = typer.Option(None)) -> None:
    """Load or generate predictions and print threshold guidance."""
    setup_logging()
    pred = predict_from_artifacts(workdir, scenario)
    settings = Settings()
    threshold = calibrated_threshold(pred, calibrate_quantile if calibrate_quantile is not None else settings.unlabeled_calibration_quantile)
    console.print(f"Predictions ready for {len(pred)} transaction(s). Suggested threshold={threshold:.3f}")


@app.command("export-submission")
def export_submission_cmd(
    workdir: Path = typer.Option(...),
    scenario: str = typer.Option(...),
    threshold: float = typer.Option(0.5),
    output: Path = typer.Option(...),
) -> None:
    """Export newline-separated transaction ids predicted as fraud/above threshold."""
    setup_logging()
    summary = export_submission(workdir, scenario, threshold, output)
    console.print(f"Exported {summary['selected']} / {summary['total']} transaction_ids to {output}")


if __name__ == "__main__":
    app()
