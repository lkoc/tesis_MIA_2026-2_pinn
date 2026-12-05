#!/usr/bin/env python3
"""Compatibilidad: delega toda sincronizacion a Google Drive API.

Este wrapper ya no usa Google Drive para escritorio ni una unidad montada.
Use preferentemente:
    python tools/sync_campaign_drive_api.py push --credentials client_secret.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable

PROJECT_NAME = "tesis_MIA_2026-2_pinn"

MINIMUM_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "tools/sync_campaign_google_drive.py",
    "notebooks_campaign/03_smoke_multicaso_semillas.ipynb",
    "notebooks_campaign/campaign_workspace/promoted_models.json",
    "notebooks_campaign/campaign_workspace/stage0_fem_cache.json",
    "notebooks_campaign/campaign_workspace/stage0_fem_mesh_independence.md",
    "notebooks_campaign/campaign_workspace/stage0_mms_audit.json",
    "notebooks_campaign/campaign_workspace/stage2_selection_summary.json",
)

MINIMUM_DIRECTORIES = (
    "src/pinn_thermal",
    "cases",
    "notebooks_campaign/campaign_workspace/fem_references",
    "notebooks_campaign/campaign_workspace/stage3_multicase_smoke",
)

IGNORED_DIRECTORY_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".ipynb_checkpoints",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_is_changed(source: Path, destination: Path) -> bool:
    if not destination.is_file():
        return source.is_file()
    if source.stat().st_size != destination.stat().st_size:
        return True
    return sha256_file(source) != sha256_file(destination)


def copy_file(source: Path, destination: Path, dry_run: bool = False) -> bool:
    if not source.is_file():
        return False
    if not file_is_changed(source, destination):
        return False
    if dry_run:
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".sync_tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return True


def copy_directory(source: Path, destination: Path, dry_run: bool = False) -> tuple[int, int]:
    changed = 0
    seen = 0
    if not source.is_dir():
        return 0, 0

    for source_path in source.rglob("*"):
        if any(part in IGNORED_DIRECTORY_NAMES for part in source_path.parts):
            continue
        if source_path.is_file():
            seen += 1
            relative = source_path.relative_to(source)
            if copy_file(source_path, destination / relative, dry_run=dry_run):
                changed += 1

    return changed, seen


def iter_minimum_items() -> Iterable[str]:
    yield from MINIMUM_FILES
    yield from MINIMUM_DIRECTORIES


def resolve_project_directory(drive_root: Path, project_name: str = PROJECT_NAME) -> Path:
    drive_root = drive_root.expanduser().resolve()
    if (drive_root / "pyproject.toml").is_file() or (drive_root / "src").is_dir():
        return drive_root
    if drive_root.name.lower() == project_name.lower():
        return drive_root

    return drive_root / project_name


def find_local_drive_root() -> Path | None:
    configured = os.environ.get("PINN_V4_DRIVE_ROOT") or os.environ.get("GOOGLE_DRIVE_ROOT")
    if configured:
        path = Path(configured).expanduser()
        if path.exists():
            return path

    if "/content/drive" in os.environ.get("PATH", "") or Path("/content/drive").is_dir():
        return Path("/content/drive/MyDrive")

    if platform.system() != "Windows":
        return None

    candidates: list[Path] = []
    for drive_letter in "GHIJKLMNOPQRSTUVWXYZ":
        drive = Path(f"{drive_letter}:/")
        if not drive.exists():
            continue
        candidates.extend(
            (
                drive / "Mi unidad",
                drive / "My Drive",
                drive / "Google Drive",
                drive,
            )
        )

    for candidate in candidates:
        if (candidate / PROJECT_NAME).is_dir():
            return candidate
        if (candidate / "pyproject.toml").is_file():
            return candidate
        if candidate.is_dir():
            return candidate

    return None


def status_item(source_root: Path, destination_root: Path, item: str) -> tuple[str, str]:
    source = source_root / item
    destination = destination_root / item

    if source.is_file() or destination.is_file():
        source_status = "OK" if source.is_file() else "FALTA"
        if source.is_file() and destination.is_file() and not file_is_changed(source, destination):
            content_status = "sin cambios"
        elif source.is_file() and not destination.is_file():
            content_status = "faltante en destino"
        elif source.is_file() and destination.is_file():
            content_status = "contenido distinto"
        else:
            content_status = "faltante en fuente"
        return source_status, content_status

    if source.is_dir() or destination.is_dir():
        source_files = (
            sum(1 for path in source.rglob("*") if path.is_file() and not any(part in IGNORED_DIRECTORY_NAMES for part in path.parts))
            if source.is_dir()
            else 0
        )
        destination_files = (
            sum(1 for path in destination.rglob("*") if path.is_file() and not any(part in IGNORED_DIRECTORY_NAMES for part in path.parts))
            if destination.is_dir()
            else 0
        )
        if source_files == 0:
            content_status = "faltante en fuente" if source_files == 0 else "sin cambios"
        elif source_files == destination_files:
            content_status = f"{source_files} archivos; revisar hashes"
        else:
            content_status = f"{source_files} archivos fuente / {destination_files} destino"
        return ("OK" if source.is_dir() else "FALTA"), content_status

    return "FALTA", "faltante en ambos"


def write_manifest(destination: Path, direction: str, changed_files: int, changed_directory_files: int) -> Path:
    from datetime import datetime, timezone

    manifest = destination / ".campaign_sync_manifest.json"
    payload = {
        "project": PROJECT_NAME,
        "direction": direction,
        "changed_files": changed_files,
        "changed_directory_files": changed_directory_files,
        "synced_items": list(iter_minimum_items()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    destination.mkdir(parents=True, exist_ok=True)
    temporary = manifest.with_name(manifest.name + ".sync_tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, manifest)
    return manifest


def sync(direction: str, source_root: Path, destination_root: Path, dry_run: bool = False) -> tuple[int, int]:
    changed_files = 0
    changed_directory_files = 0

    for item in MINIMUM_FILES:
        source = source_root / item
        destination = destination_root / item
        if copy_file(source, destination, dry_run=dry_run):
            changed_files += 1

    for item in MINIMUM_DIRECTORIES:
        source = source_root / item
        destination = destination_root / item
        changed, _seen = copy_directory(source, destination, dry_run=dry_run)
        changed_directory_files += changed

    if not dry_run:
        write_manifest(destination_root, direction, changed_files, changed_directory_files)

    return changed_files, changed_directory_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sincroniza la Etapa 3 entre el equipo local y Google Drive")
    parser.add_argument("direction", choices=("init", "push", "pull", "status"))
    parser.add_argument("--drive-root", help="Raiz de Google Drive o carpeta directa del proyecto")
    parser.add_argument("--project-name", default=PROJECT_NAME, help="Nombre de la carpeta del proyecto en Drive")
    parser.add_argument("--local-root", help="Raiz local del repositorio")
    parser.add_argument("--dry-run", action="store_true", help="Solo informa cambios; no escribe archivos")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    local_root = Path(args.local_root).expanduser().resolve() if args.local_root else Path(__file__).resolve().parents[1]
    api_script = local_root / "tools" / "sync_campaign_drive_api.py"
    if not api_script.is_file():
        print("No existe tools/sync_campaign_drive_api.py", file=sys.stderr)
        return 2

    command = [sys.executable, str(api_script), args.direction, "--local-root", str(local_root)]
    result = subprocess.run(command, check=False)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
