#!/usr/bin/env python3
r"""Sincroniza el workspace minimo de la campana mediante Google Drive API.

No usa Google Drive para escritorio ni requiere una unidad montada.

Primera configuracion local:
  1. Cree un cliente OAuth "Desktop app" en Google Cloud.
  2. Descargue el JSON de credenciales.
  3. Ejecute:
     python tools/sync_campaign_drive_api.py push \
       --credentials C:\ruta\client_secret.json

Colab usa google.colab.auth.authenticate_user() y no necesita un JSON local.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

PROJECT_NAME = "tesis_MIA_2026-2_pinn"
DRIVE_FOLDER_NAME = PROJECT_NAME
ARCHIVE_NAME = f"{PROJECT_NAME}_campaign_sync.zip"
MARKER_NAME = f"{PROJECT_NAME}_campaign_marker.json"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"

MINIMUM_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "tools/sync_campaign_google_drive.py",
    "tools/sync_campaign_drive_api.py",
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
IGNORED_SUFFIXES = (".tmp", ".sync_tmp")


def iter_minimum_items() -> Iterable[str]:
    yield from MINIMUM_FILES
    yield from MINIMUM_DIRECTORIES


def ensure_drive_packages() -> None:
    try:
        import google.auth  # noqa: F401
        import google_auth_oauthlib  # noqa: F401
        import googleapiclient  # noqa: F401
        return
    except ImportError:
        print("[Google Drive API] Instalando dependencias OAuth...")
        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "google-api-python-client",
            "google-auth-oauthlib",
        ])


def detect_in_colab(args) -> bool:
    if getattr(args, "colab", False):
        return True
    if os.environ.get("PINN_V4_FORCE_COLAB") == "1":
        return True
    return False


def default_user_paths() -> tuple[Path, Path]:
    home = Path.home()
    config_dir = home / ".config" / "pinn-thermal"
    return (
        config_dir / "google_drive_oauth.json",
        config_dir / "google_drive_token.json",
    )


def resolve_credentials_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()

    env_path = os.environ.get("GOOGLE_DRIVE_OAUTH_CREDENTIALS")
    if env_path:
        return Path(env_path).expanduser().resolve()

    repo_secret = Path(__file__).resolve().parents[1] / ".secrets" / "google_drive_oauth.json"
    if repo_secret.is_file():
        return repo_secret

    default_credentials, _ = default_user_paths()
    return default_credentials


def resolve_token_path(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()

    env_path = os.environ.get("GOOGLE_DRIVE_TOKEN")
    if env_path:
        return Path(env_path).expanduser().resolve()

    repo_token = Path(__file__).resolve().parents[1] / "notebooks_campaign" / "campaign_workspace" / "drive_api_token.json"
    if repo_token.is_file():
        return repo_token

    _, default_token = default_user_paths()
    return default_token


def get_colab_credentials():
    try:
        from google.colab import auth as colab_auth
        import google.auth

        colab_auth.authenticate_user()
        credentials, _ = google.auth.default()
        return credentials
    except Exception as exc:
        raise RuntimeError(
            "No se pudo autenticar Google Drive desde Colab. "
            "Ejecute una celda nueva y autorice el acceso solicitado."
        ) from exc


def get_local_credentials(credentials_path: Path, token_path: Path):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    credentials = None
    if token_path.is_file():
        try:
            credentials = Credentials.from_authorized_user_file(str(token_path), [DRIVE_SCOPE])
        except Exception:
            credentials = None

    if credentials and credentials.valid:
        return credentials

    if credentials and credentials.expired and credentials.refresh_token:
        try:
            credentials.refresh(Request())
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(credentials.to_json(), encoding="utf-8")
            return credentials
        except Exception:
            credentials = None

    if not credentials_path.is_file():
        raise RuntimeError(
            "No se encontraron credenciales OAuth de Google. "
            "Cree un cliente OAuth Desktop app en Google Cloud y descargue su JSON. "
            f"Coloque el archivo en {credentials_path} o pase --credentials."
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(credentials_path), [DRIVE_SCOPE])
    credentials = flow.run_local_server(port=0, open_browser=True)
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(credentials.to_json(), encoding="utf-8")
    print(f"[Google Drive API] Token guardado en: {token_path}")
    return credentials


def get_service_credentials(service_account_path: str | None):
    if not service_account_path:
        return None

    from google.oauth2 import service_account

    return service_account.Credentials.from_service_account_file(
        service_account_path,
        scopes=[DRIVE_SCOPE],
    )


def authenticate(args):
    ensure_drive_packages()

    service_account_path = args.service_account or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if service_account_path:
        credentials = get_service_credentials(service_account_path)
        if credentials:
            return credentials

    if detect_in_colab(args):
        return get_colab_credentials()

    credentials_path = resolve_credentials_path(args.credentials)
    token_path = resolve_token_path(args.token)
    return get_local_credentials(credentials_path, token_path)


def build_service(credentials):
    from googleapiclient.discovery import build

    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def escape_drive_query_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def find_file(service, name: str, parent_id: str | None = None, mime_type: str | None = None):
    query_parts = [f"name='{escape_drive_query_value(name)}'", "trashed=false"]
    if parent_id:
        query_parts.append(f"'{escape_drive_query_value(parent_id)}' in parents")
    if mime_type:
        query_parts.append(f"mimeType='{escape_drive_query_value(mime_type)}'")

    response = service.files().list(
        q=" and ".join(query_parts),
        spaces="drive",
        fields="files(id,name,mimeType,size,modifiedTime)",
        pageSize=10,
        supportsAllDrives=True,
        includeItemsFromAllDrives=True,
    ).execute()

    files = response.get("files", [])
    return files[0] if files else None


def ensure_drive_folder(service) -> dict:
    existing = find_file(
        service,
        DRIVE_FOLDER_NAME,
        mime_type="application/vnd.google-apps.folder",
    )
    if existing:
        return existing

    created = service.files().create(
        body={
            "name": DRIVE_FOLDER_NAME,
            "mimeType": "application/vnd.google-apps.folder",
        },
        fields="id,name,mimeType",
        supportsAllDrives=True,
    ).execute()
    print(f"[Google Drive API] Carpeta creada: {created['name']} ({created['id']})")
    return created


def should_ignore_relative(relative: Path) -> bool:
    if any(part in IGNORED_DIRECTORY_NAMES for part in relative.parts):
        return True
    if relative.name.endswith(IGNORED_SUFFIXES):
        return True
    return False


def build_archive(local_root: Path, archive_path: Path) -> tuple[int, int]:
    direct_files = 0
    directory_files = 0

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for item in MINIMUM_FILES:
            source = local_root / item
            if source.is_file() and not should_ignore_relative(Path(item)):
                archive.write(source, arcname=item)
                direct_files += 1

        for item in MINIMUM_DIRECTORIES:
            source = local_root / item
            if not source.is_dir():
                continue
            for source_path in source.rglob("*"):
                relative = source_path.relative_to(local_root)
                if should_ignore_relative(relative):
                    continue
                if source_path.is_file():
                    archive.write(source_path, arcname=relative.as_posix())
                    directory_files += 1

    return direct_files, directory_files


def safe_extract_archive(archive_path: Path, destination_root: Path) -> None:
    destination_root = destination_root.resolve()
    destination_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_path, "r") as archive:
        for member in archive.infolist():
            relative = Path(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"Archivo ZIP inseguro: {member.filename}")
            target = (destination_root / relative).resolve()
            try:
                target.relative_to(destination_root)
            except ValueError as exc:
                raise RuntimeError(f"Archivo ZIP fuera de la raiz: {member.filename}") from exc

        archive.extractall(destination_root)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def upload_archive(service, folder: dict, local_root: Path) -> dict:
    from googleapiclient.http import MediaFileUpload

    temp_dir = Path(tempfile.gettempdir())
    archive_path = temp_dir / ARCHIVE_NAME
    direct_files, directory_files = build_archive(local_root, archive_path)

    existing = find_file(service, ARCHIVE_NAME, parent_id=folder["id"])
    media = MediaFileUpload(str(archive_path), mimetype="application/zip", resumable=True)

    if existing:
        uploaded = service.files().update(
            fileId=existing["id"],
            media_body=media,
            fields="id,name,size,modifiedTime",
            supportsAllDrives=True,
        ).execute()
    else:
        uploaded = service.files().create(
            body={"name": ARCHIVE_NAME, "parents": [folder["id"]]},
            media_body=media,
            fields="id,name,size,modifiedTime",
            supportsAllDrives=True,
        ).execute()

    print(
        f"[Google Drive API] Subido: {uploaded['name']} | "
        f"tamano={archive_path.stat().st_size} bytes | "
        f"archivos={direct_files + directory_files}"
    )
    archive_path.unlink(missing_ok=True)
    return uploaded


def download_archive(service, folder: dict, local_root: Path) -> bool:
    from googleapiclient.http import MediaIoBaseDownload

    existing = find_file(service, ARCHIVE_NAME, parent_id=folder["id"])
    if not existing:
        print("[Google Drive API] El archivo de sincronizacion aun no existe. Ejecuta push desde el equipo local.")
        return False

    temp_dir = Path(tempfile.gettempdir())
    archive_path = temp_dir / f"{PROJECT_NAME}_download.zip"

    request = service.files().get_media(
        fileId=existing["id"],
        supportsAllDrives=True,
    )
    with archive_path.open("wb") as stream:
        downloader = MediaIoBaseDownload(stream, request, chunksize=1024 * 1024)
        done = False
        while not done:
            _status, done = downloader.next_chunk()

    safe_extract_archive(archive_path, local_root)
    print(
        f"[Google Drive API] Descargado: {existing['name']} | "
        f"tamano={archive_path.stat().st_size} bytes | SHA256={sha256_file(archive_path)}"
    )
    archive_path.unlink(missing_ok=True)
    return True


def upload_marker(service, folder: dict) -> None:
    from googleapiclient.http import MediaInMemoryUpload

    payload = json.dumps({
        "project": PROJECT_NAME,
        "archive": ARCHIVE_NAME,
        "transport": "google-drive-api",
    }, ensure_ascii=False, indent=2).encode("utf-8")

    existing = find_file(service, MARKER_NAME, parent_id=folder["id"])
    media = MediaInMemoryUpload(payload, mimetype="application/json", resumable=True)

    if existing:
        service.files().update(
            fileId=existing["id"],
            media_body=media,
            fields="id,name",
            supportsAllDrives=True,
        ).execute()
    else:
        service.files().create(
            body={"name": MARKER_NAME, "parents": [folder["id"]]},
            media_body=media,
            fields="id,name",
            supportsAllDrives=True,
        ).execute()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sincroniza la campana por Google Drive API sin Google Drive para escritorio",
    )
    parser.add_argument("direction", choices=("init", "push", "pull", "status"))
    parser.add_argument("--local-root", help="Raiz local del repositorio")
    parser.add_argument("--credentials", help="JSON OAuth Desktop app")
    parser.add_argument("--token", help="Ruta de token OAuth local")
    parser.add_argument("--service-account", help="Ruta JSON de cuenta de servicio")
    parser.add_argument("--colab", action="store_true", help="Usar autenticacion nativa de Google Colab")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    local_root = (
        Path(args.local_root).expanduser().resolve()
        if args.local_root
        else Path(__file__).resolve().parents[1]
    )

    try:
        credentials = authenticate(args)
    except RuntimeError as exc:
        print(f"[Google Drive API] {exc}", file=sys.stderr)
        return 2

    service = build_service(credentials)
    folder = ensure_drive_folder(service)

    print(f"Proyecto local: {local_root}")
    print(f"Google Drive carpeta: {folder['name']} ({folder['id']})")

    if args.direction == "init":
        upload_marker(service, folder)
        print("[Google Drive API] Carpeta y marcador inicializados.")
        return 0

    if args.direction == "push":
        upload_marker(service, folder)
        upload_archive(service, folder, local_root)
        return 0

    if args.direction == "pull":
        if not download_archive(service, folder, local_root):
            return 2
        return 0

    remote_archive = find_file(service, ARCHIVE_NAME, parent_id=folder["id"])
    if remote_archive:
        print(
            f"Archivo remoto: {remote_archive['name']} | "
            f"tamano={remote_archive.get('size', 'desconocido')} | "
            f"modificado={remote_archive.get('modifiedTime', 'desconocido')}"
        )
    else:
        print("Archivo remoto: aun no existe")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
