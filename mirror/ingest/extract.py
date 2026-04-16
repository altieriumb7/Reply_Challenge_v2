"""Zip discovery and extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
import zipfile

LOGGER = logging.getLogger(__name__)

IGNORED_NAMES = {"__MACOSX", ".DS_Store"}
REQUIRED_FILES = {"transactions.csv", "users.json", "locations.json", "sms.json", "mails.json"}


@dataclass(slots=True)
class ExtractedArchive:
    """Information about an extracted archive."""

    zip_path: Path
    scenario_name: str
    extracted_path: Path


def discover_zip_files(data_path: Path) -> list[Path]:
    """Find all zip files at any depth under the data path."""
    return sorted(data_path.rglob("*.zip"))


def _is_junk(member: zipfile.ZipInfo) -> bool:
    parts = Path(member.filename).parts
    return any(
        part in IGNORED_NAMES or part.startswith("._")
        for part in parts
        if part not in {"", "/"}
    )


def extract_archive(zip_path: Path, raw_root: Path) -> ExtractedArchive:
    """Extract a single archive into an isolated scenario directory."""
    scenario_name = zip_path.stem
    target = raw_root / scenario_name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not _is_junk(m)]
        top_folders = {Path(m.filename).parts[0] for m in members if Path(m.filename).parts}
        if not top_folders:
            raise ValueError(f"Archive {zip_path} has no usable members")
        for member in members:
            zf.extract(member, target)

    LOGGER.info("Extracted %s to %s", zip_path.name, target)
    return ExtractedArchive(zip_path=zip_path, scenario_name=scenario_name, extracted_path=target)


def extract_all(data_path: Path, raw_root: Path) -> list[ExtractedArchive]:
    """Discover and extract all archives under data path."""
    archives = discover_zip_files(data_path)
    results: list[ExtractedArchive] = []
    for archive in archives:
        results.append(extract_archive(archive, raw_root))
    return results


def _has_required_files(path: Path) -> bool:
    if not path.is_dir():
        return False
    names = {p.name for p in path.iterdir() if p.is_file()}
    return REQUIRED_FILES.issubset(names)


def discover_scenario_dirs(root: Path) -> list[Path]:
    """Discover scenario directories containing expected data files."""
    scenarios: list[Path] = []
    for path in root.rglob("*"):
        if _has_required_files(path):
            scenarios.append(path)
    return sorted(set(scenarios))


def stage_folder_scenarios(data_path: Path, raw_root: Path) -> list[Path]:
    """Copy scenario folders from data_path into raw_root when no zip is present."""
    copied: list[Path] = []
    for scenario in discover_scenario_dirs(data_path):
        rel = scenario.name
        target = raw_root / "direct" / rel
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(scenario, target)
        copied.append(target)
    return copied
