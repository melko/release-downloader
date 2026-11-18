#!/usr/bin/env python3

"""
Controlla, scarica e registra nuove release software.

Provider supportati:
- GitHub
- GitLab.com
- GitLab self-managed

Dipendenze:
    python -m pip install requests packaging

Esempi:
    python release_downloader.py
    python release_downloader.py --config software.json
    python release_downloader.py --check-only
    python release_downloader.py --yes

Variabili d'ambiente:
    GITHUB_TOKEN
    GITLAB_TOKEN
    CI_JOB_TOKEN
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

import requests

from packaging.version import InvalidVersion, Version


GITHUB_API_URL = "https://api.github.com"
GITHUB_API_VERSION = "2022-11-28"

REQUEST_TIMEOUT_SECONDS = 30
DOWNLOAD_TIMEOUT_SECONDS = 300
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
DEFAULT_MAX_PAGES = 5


class ReleaseDownloaderError(Exception):
    """Errore gestito dell'applicazione."""


@dataclass
class ReleaseAsset:
    """Asset scaricabile associato a una release."""

    name: str
    download_url: str
    kind: str = "asset"


@dataclass
class ReleaseInfo:
    """Rappresentazione normalizzata di una release."""

    provider: str
    version: str
    tag_name: str
    release_name: str
    prerelease: bool
    draft: bool
    published_at: str | None
    html_url: str
    assets: list[ReleaseAsset]
    source_zip_url: str | None


def normalize_version(version: str) -> str:
    """
    Normalizza alcuni prefissi comuni.

    Esempi:
        v1.2.3              -> 1.2.3
        release-v1.2.3      -> 1.2.3
        refs/tags/v2.0      -> 2.0
    """

    normalized = version.strip()

    if normalized.lower().startswith("refs/tags/"):
        normalized = normalized[len("refs/tags/"):]

    normalized = re.sub(
        r"^(?:release[-_/]?)?v(?=\d)",
        "",
        normalized,
        flags=re.IGNORECASE,
    )

    return normalized


def comparable_version(version: str) -> Version | None:
    """
    Converte una versione in packaging.version.Version.

    Restituisce None per tag che non seguono una sintassi
    confrontabile, per esempio alcuni tag basati su date o nomi.
    """

    normalized = normalize_version(version)

    try:
        return Version(normalized)
    except InvalidVersion:
        return None


def versions_equal(first: str, second: str) -> bool:
    """Confronta due versioni, usando packaging quando possibile."""

    first_parsed = comparable_version(first)
    second_parsed = comparable_version(second)

    if first_parsed is not None and second_parsed is not None:
        return first_parsed == second_parsed

    return normalize_version(first).casefold() == normalize_version(
        second
    ).casefold()


def is_newer_version(candidate: str, current: str) -> bool | None:
    """
    Confronta semanticamente due versioni.

    Restituisce:
    - True se candidate è più recente;
    - False se candidate è uguale o precedente;
    - None se il confronto semantico non è possibile.
    """

    candidate_parsed = comparable_version(candidate)
    current_parsed = comparable_version(current)

    if candidate_parsed is None or current_parsed is None:
        return None

    return candidate_parsed > current_parsed


def matches_any_pattern(value: str, patterns: list[str]) -> bool:
    """Restituisce True se almeno una regex corrisponde."""

    return any(
        re.search(pattern, value, flags=re.IGNORECASE)
        for pattern in patterns
    )


def matches_all_patterns(value: str, patterns: list[str]) -> bool:
    """Restituisce True se tutte le regex corrispondono."""

    return all(
        re.search(pattern, value, flags=re.IGNORECASE)
        for pattern in patterns
    )


def print_progress(downloaded: int, total: int) -> None:
    """Mostra l'avanzamento del download."""

    downloaded_mb = downloaded / 1024 / 1024

    if total <= 0:
        print(
            f"\rScaricati {downloaded_mb:.1f} MB",
            end="",
            flush=True,
        )
        return

    total_mb = total / 1024 / 1024
    percentage = downloaded * 100 / total

    print(
        f"\rDownload: {percentage:6.2f}% "
        f"({downloaded_mb:.1f}/{total_mb:.1f} MB)",
        end="",
        flush=True,
    )


def safe_filename(filename: str) -> str:
    """
    Elimina componenti di percorso potenzialmente pericolose.

    Mantiene solamente il nome finale del file.
    """

    filename = unquote(filename)
    filename = filename.replace("\\", "/")
    filename = filename.rsplit("/", 1)[-1].strip()

    if not filename or filename in {".", ".."}:
        raise ReleaseDownloaderError(
            "Nome file non valido restituito dal provider."
        )

    return filename


def filename_from_url(url: str, fallback: str = "download") -> str:
    """Ricava un nome file da un URL."""

    parsed = urlparse(url)
    candidate = Path(unquote(parsed.path)).name

    if not candidate:
        candidate = fallback

    return safe_filename(candidate)


class ReleaseProvider(ABC):
    """Interfaccia comune per i provider di release."""

    @abstractmethod
    def list_releases(
        self,
        repository_url: str,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[ReleaseInfo]:
        """Restituisce le release normalizzate del repository."""

    @abstractmethod
    def download(
        self,
        url: str,
        destination: Path,
    ) -> None:
        """Scarica un asset nella destinazione indicata."""


class HttpReleaseProvider(ReleaseProvider):
    """Funzioni HTTP condivise dai provider."""

    provider_name = "http"

    def __init__(self) -> None:
        self.session = requests.Session()

    def download(
        self,
        url: str,
        destination: Path,
    ) -> None:
        """
        Scarica prima in un file .part e lo rinomina al completamento.
        """

        destination.parent.mkdir(parents=True, exist_ok=True)

        partial_file = destination.with_name(
            destination.name + ".part"
        )

        partial_file.unlink(missing_ok=True)

        try:
            with self.session.get(
                url,
                stream=True,
                timeout=(
                    REQUEST_TIMEOUT_SECONDS,
                    DOWNLOAD_TIMEOUT_SECONDS,
                ),
                allow_redirects=True,
            ) as response:
                self._check_response(response)

                total_size_header = response.headers.get(
                    "Content-Length",
                    "0",
                )

                try:
                    total_size = int(total_size_header)
                except ValueError:
                    total_size = 0

                downloaded = 0

                with partial_file.open("wb") as output_file:
                    for chunk in response.iter_content(
                        chunk_size=DOWNLOAD_CHUNK_SIZE
                    ):
                        if not chunk:
                            continue

                        output_file.write(chunk)
                        downloaded += len(chunk)
                        print_progress(downloaded, total_size)

            print()

            if not partial_file.is_file():
                raise ReleaseDownloaderError(
                    "Il file temporaneo non è stato creato."
                )

            if partial_file.stat().st_size == 0:
                raise ReleaseDownloaderError(
                    "Il provider ha restituito un file vuoto."
                )

            partial_file.replace(destination)

        except Exception:
            partial_file.unlink(missing_ok=True)
            raise

    def _check_response(
        self,
        response: requests.Response,
    ) -> None:
        """Controlla una risposta HTTP e genera un errore leggibile."""

        if response.ok:
            return

        try:
            payload = response.json()

            if isinstance(payload, dict):
                message_value = payload.get(
                    "message",
                    payload.get("error", response.text),
                )

                if isinstance(message_value, dict):
                    message = json.dumps(
                        message_value,
                        ensure_ascii=False,
                    )
                else:
                    message = str(message_value)
            else:
                message = str(payload)

        except ValueError:
            message = response.text.strip()

        if not message:
            message = response.reason or "Errore HTTP"

        raise ReleaseDownloaderError(
            f"{self.provider_name}: HTTP "
            f"{response.status_code}: {message}"
        )


class GitHubProvider(HttpReleaseProvider):
    """Provider per repository ospitati su GitHub."""

    provider_name = "GitHub"

    def __init__(self, token: str | None = None) -> None:
        super().__init__()

        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
                "User-Agent": "release-downloader/2.0",
            }
        )

        if token:
            self.session.headers["Authorization"] = (
                f"Bearer {token}"
            )

    @staticmethod
    def parse_repository(
        repository_url: str,
    ) -> tuple[str, str]:
        """Ricava owner e repository da un URL GitHub."""

        parsed = urlparse(repository_url)

        if parsed.scheme not in {"http", "https"}:
            raise ReleaseDownloaderError(
                f"URL GitHub non valido: {repository_url}"
            )

        if parsed.netloc.lower() not in {
            "github.com",
            "www.github.com",
        }:
            raise ReleaseDownloaderError(
                f"Host GitHub non valido: {parsed.netloc}"
            )

        path_parts = [
            part
            for part in parsed.path.split("/")
            if part
        ]

        if len(path_parts) < 2:
            raise ReleaseDownloaderError(
                "Impossibile ricavare owner e repository da: "
                f"{repository_url}"
            )

        owner = path_parts[0]
        repository = path_parts[1]

        if repository.endswith(".git"):
            repository = repository[:-4]

        return owner, repository

    def list_releases(
        self,
        repository_url: str,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[ReleaseInfo]:
        """Legge e normalizza le release GitHub."""

        owner, repository = self.parse_repository(repository_url)
        normalized_releases: list[ReleaseInfo] = []

        for page in range(1, max_pages + 1):
            api_url = (
                f"{GITHUB_API_URL}/repos/"
                f"{owner}/{repository}/releases"
            )

            response = self.session.get(
                api_url,
                params={
                    "per_page": 100,
                    "page": page,
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            self._check_response(response)
            page_items = response.json()

            if not isinstance(page_items, list):
                raise ReleaseDownloaderError(
                    "Risposta inattesa da GitHub per "
                    f"{owner}/{repository}."
                )

            for release in page_items:
                if not isinstance(release, dict):
                    continue

                normalized_releases.append(
                    self._normalize_release(release)
                )

            if len(page_items) < 100:
                break

        return normalized_releases

    @staticmethod
    def _normalize_release(
        release: dict[str, Any],
    ) -> ReleaseInfo:
        """Converte una release GitHub nel formato comune."""

        tag_name = str(
            release.get("tag_name", "")
        ).strip()

        if not tag_name:
            raise ReleaseDownloaderError(
                "GitHub ha restituito una release senza tag."
            )

        normalized_assets: list[ReleaseAsset] = []

        for asset in release.get("assets") or []:
            if not isinstance(asset, dict):
                continue

            download_url = str(
                asset.get("browser_download_url", "")
            ).strip()

            if not download_url:
                continue

            asset_name = str(asset.get("name", "")).strip()

            if not asset_name:
                asset_name = filename_from_url(
                    download_url,
                    fallback="github-asset",
                )

            normalized_assets.append(
                ReleaseAsset(
                    name=safe_filename(asset_name),
                    download_url=download_url,
                    kind="asset",
                )
            )

        source_zip_url = release.get("zipball_url")

        if source_zip_url is not None:
            source_zip_url = str(source_zip_url).strip() or None

        return ReleaseInfo(
            provider="github",
            version=normalize_version(tag_name),
            tag_name=tag_name,
            release_name=str(
                release.get("name") or tag_name
            ),
            prerelease=bool(
                release.get("prerelease", False)
            ),
            draft=bool(release.get("draft", False)),
            published_at=release.get("published_at"),
            html_url=str(release.get("html_url", "")),
            assets=normalized_assets,
            source_zip_url=source_zip_url,
        )

    def _check_response(
        self,
        response: requests.Response,
    ) -> None:
        """Aggiunge informazioni sul rate limit agli errori GitHub."""

        if response.ok:
            return

        remaining = response.headers.get(
            "X-RateLimit-Remaining"
        )
        reset = response.headers.get("X-RateLimit-Reset")

        try:
            super()._check_response(response)
        except ReleaseDownloaderError as error:
            if remaining == "0":
                raise ReleaseDownloaderError(
                    f"{error}. Rate limit GitHub esaurito; "
                    f"reset Unix time: {reset}"
                ) from error

            raise


class GitLabProvider(HttpReleaseProvider):
    """
    Provider per GitLab.com e istanze GitLab self-managed.
    """

    provider_name = "GitLab"

    def __init__(
        self,
        token: str | None = None,
        job_token: str | None = None,
    ) -> None:
        super().__init__()

        self.session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": "release-downloader/2.0",
            }
        )

        if token:
            self.session.headers["PRIVATE-TOKEN"] = token
        elif job_token:
            self.session.headers["JOB-TOKEN"] = job_token

    @staticmethod
    def parse_repository(
        repository_url: str,
    ) -> tuple[str, str]:
        """
        Ricava URL base e percorso progetto.

        Esempio:
            https://gitlab.com/gruppo/progetto
            ->
            https://gitlab.com
            gruppo/progetto
        """

        parsed = urlparse(repository_url)

        if parsed.scheme not in {"http", "https"}:
            raise ReleaseDownloaderError(
                f"URL GitLab non valido: {repository_url}"
            )

        if not parsed.netloc:
            raise ReleaseDownloaderError(
                f"Host GitLab mancante: {repository_url}"
            )

        project_path = parsed.path.strip("/")

        if project_path.endswith(".git"):
            project_path = project_path[:-4]

        if not project_path or "/" not in project_path:
            raise ReleaseDownloaderError(
                "Impossibile ricavare namespace e progetto da: "
                f"{repository_url}"
            )

        base_url = f"{parsed.scheme}://{parsed.netloc}"

        return base_url, project_path

    def list_releases(
        self,
        repository_url: str,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> list[ReleaseInfo]:
        """Legge e normalizza le release GitLab."""

        base_url, project_path = self.parse_repository(
            repository_url
        )

        encoded_project = quote(project_path, safe="")

        api_url = (
            f"{base_url}/api/v4/projects/"
            f"{encoded_project}/releases"
        )

        normalized_releases: list[ReleaseInfo] = []

        for page in range(1, max_pages + 1):
            response = self.session.get(
                api_url,
                params={
                    "per_page": 100,
                    "page": page,
                    "order_by": "released_at",
                    "sort": "desc",
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            self._check_response(response)
            page_items = response.json()

            if not isinstance(page_items, list):
                raise ReleaseDownloaderError(
                    "Risposta inattesa da GitLab per "
                    f"{project_path}."
                )

            for release in page_items:
                if not isinstance(release, dict):
                    continue

                normalized_releases.append(
                    self._normalize_release(
                        release=release,
                        base_url=base_url,
                        project_path=project_path,
                    )
                )

            next_page = response.headers.get(
                "X-Next-Page",
                "",
            ).strip()

            if not next_page or len(page_items) < 100:
                break

        return normalized_releases

    @staticmethod
    def _normalize_release(
        release: dict[str, Any],
        base_url: str,
        project_path: str,
    ) -> ReleaseInfo:
        """Converte una release GitLab nel formato comune."""

        tag_name = str(
            release.get("tag_name", "")
        ).strip()

        if not tag_name:
            raise ReleaseDownloaderError(
                "GitLab ha restituito una release senza tag."
            )

        release_name = str(
            release.get("name") or tag_name
        )

        assets_section = release.get("assets") or {}

        if not isinstance(assets_section, dict):
            assets_section = {}

        normalized_assets: list[ReleaseAsset] = []

        # Asset link aggiunti esplicitamente alla release.
        for asset in assets_section.get("links") or []:
            if not isinstance(asset, dict):
                continue

            download_url = str(
                asset.get("direct_asset_url")
                or asset.get("url")
                or ""
            ).strip()

            if not download_url:
                continue

            asset_name = str(
                asset.get("name") or ""
            ).strip()

            if not asset_name:
                asset_name = filename_from_url(
                    download_url,
                    fallback="gitlab-asset",
                )

            normalized_assets.append(
                ReleaseAsset(
                    name=safe_filename(asset_name),
                    download_url=download_url,
                    kind=str(
                        asset.get("link_type") or "asset"
                    ).lower(),
                )
            )

        source_zip_url: str | None = None
        project_name = project_path.rsplit("/", 1)[-1]

        # Archivi sorgente generati da GitLab.
        for source in assets_section.get("sources") or []:
            if not isinstance(source, dict):
                continue

            source_format = str(
                source.get("format", "")
            ).strip().lower()

            source_url = str(
                source.get("url", "")
            ).strip()

            if not source_url:
                continue

            if source_format:
                generated_name = (
                    f"{project_name}-{tag_name}."
                    f"{source_format}"
                )
            else:
                generated_name = filename_from_url(
                    source_url,
                    fallback=(
                        f"{project_name}-{tag_name}-source"
                    ),
                )

            normalized_assets.append(
                ReleaseAsset(
                    name=safe_filename(generated_name),
                    download_url=source_url,
                    kind="source",
                )
            )

            if source_format == "zip":
                source_zip_url = source_url

        # GitLab non ha un flag prerelease equivalente a GitHub.
        prerelease_text = f"{tag_name} {release_name}"

        prerelease = bool(
            re.search(
                r"(?i)(?:^|[._+\-\s])"
                r"(alpha|beta|rc|preview|pre|nightly)"
                r"(?:[._+\-]?\d*)?"
                r"(?:$|[._+\-\s])",
                prerelease_text,
            )
        )

        project_url = f"{base_url}/{project_path}"
        encoded_tag = quote(tag_name, safe="")

        return ReleaseInfo(
            provider="gitlab",
            version=normalize_version(tag_name),
            tag_name=tag_name,
            release_name=release_name,
            prerelease=prerelease,
            draft=False,
            published_at=release.get(
                "released_at",
                release.get("created_at"),
            ),
            html_url=(
                f"{project_url}/-/releases/{encoded_tag}"
            ),
            assets=normalized_assets,
            source_zip_url=source_zip_url,
        )


def release_is_allowed(
    release: ReleaseInfo,
    filters: dict[str, Any],
) -> bool:
    """Applica i filtri configurati a una release."""

    include_prereleases = bool(
        filters.get("include_prereleases", False)
    )

    include_drafts = bool(
        filters.get("include_drafts", False)
    )

    if release.draft and not include_drafts:
        return False

    if release.prerelease and not include_prereleases:
        return False

    searchable_value = (
        f"{release.tag_name} {release.release_name}"
    )

    excluded_patterns = filters.get(
        "exclude_version_patterns",
        [
            r"(?:^|[._+\-\s])alpha(?:$|[._+\-\s\d])",
            r"(?:^|[._+\-\s])beta(?:$|[._+\-\s\d])",
            r"(?:^|[._+\-\s])rc\d*(?:$|[._+\-\s])",
            r"(?:^|[._+\-\s])preview(?:$|[._+\-\s\d])",
            r"(?:^|[._+\-\s])nightly(?:$|[._+\-\s\d])",
        ],
    )

    if excluded_patterns and matches_any_pattern(
        searchable_value,
        excluded_patterns,
    ):
        return False

    included_patterns = filters.get(
        "include_version_patterns",
        [],
    )

    if included_patterns and not matches_all_patterns(
        searchable_value,
        included_patterns,
    ):
        return False

    return True


def find_latest_allowed_release(
    releases: list[ReleaseInfo],
    filters: dict[str, Any],
) -> ReleaseInfo | None:
    """
    Seleziona la release valida più recente.

    Se tutte le versioni sono semanticamente confrontabili, usa il
    confronto di packaging.version. In caso contrario mantiene l'ordine
    restituito dal provider.
    """

    allowed_releases = [
        release
        for release in releases
        if release_is_allowed(release, filters)
    ]

    if not allowed_releases:
        return None

    parsed_releases: list[
        tuple[Version, ReleaseInfo]
    ] = []

    for release in allowed_releases:
        parsed = comparable_version(release.version)

        if parsed is None:
            return allowed_releases[0]

        parsed_releases.append((parsed, release))

    _, latest = max(
        parsed_releases,
        key=lambda item: item[0],
    )

    return latest


def release_is_newer(
    latest: ReleaseInfo,
    current_version: str,
    ordered_releases: list[ReleaseInfo],
    filters: dict[str, Any],
) -> bool:
    """
    Decide se la release selezionata è più recente.

    Per versioni semantiche usa packaging.version.
    Per tag proprietari usa l'ordine delle release del provider e cerca
    la versione corrente tra le release consentite.
    """

    semantic_result = is_newer_version(
        latest.version,
        current_version,
    )

    if semantic_result is not None:
        return semantic_result

    if versions_equal(latest.tag_name, current_version):
        return False

    allowed_releases = [
        release
        for release in ordered_releases
        if release_is_allowed(release, filters)
    ]

    for index, release in enumerate(allowed_releases):
        if versions_equal(
            release.tag_name,
            current_version,
        ):
            latest_index = next(
                (
                    current_index
                    for current_index, candidate
                    in enumerate(allowed_releases)
                    if candidate.tag_name == latest.tag_name
                ),
                0,
            )

            return latest_index < index

    raise ReleaseDownloaderError(
        "Impossibile confrontare semanticamente "
        f"la versione corrente '{current_version}' con "
        f"'{latest.tag_name}', e la versione corrente non è "
        "presente nell'elenco delle release. "
        "Aggiornare current_version o usare tag compatibili "
        "con il versionamento semantico."
    )


def select_asset(
    release: ReleaseInfo,
    filters: dict[str, Any],
) -> ReleaseAsset | None:
    """Seleziona un singolo asset usando i filtri configurati."""

    include_patterns = filters.get(
        "asset_include_patterns",
        [],
    )

    exclude_patterns = filters.get(
        "asset_exclude_patterns",
        [],
    )

    allowed_kinds = [
        str(kind).lower()
        for kind in filters.get("asset_kinds", [])
    ]

    matching_assets: list[ReleaseAsset] = []

    for asset in release.assets:
        if (
            allowed_kinds
            and asset.kind.lower() not in allowed_kinds
        ):
            continue

        if (
            include_patterns
            and not matches_all_patterns(
                asset.name,
                include_patterns,
            )
        ):
            continue

        if (
            exclude_patterns
            and matches_any_pattern(
                asset.name,
                exclude_patterns,
            )
        ):
            continue

        matching_assets.append(asset)

    if not matching_assets:
        return None

    if len(matching_assets) > 1:
        names = ", ".join(
            asset.name
            for asset in matching_assets
        )

        raise ReleaseDownloaderError(
            "Più asset corrispondono ai filtri: "
            f"{names}. Rendere asset_include_patterns "
            "più specifico."
        )

    return matching_assets[0]


def ask_confirmation(
    message: str,
    assume_yes: bool = False,
) -> bool:
    """Richiede una conferma interattiva."""

    if assume_yes:
        return True

    while True:
        try:
            answer = input(
                f"{message} [S/n]: "
            ).strip().lower()
        except EOFError:
            return False

        if answer in {"", "s", "si", "sì", "y", "yes"}:
            return True

        if answer in {"n", "no"}:
            return False

        print("Rispondere con 's' oppure 'n'.")


def load_config(config_path: Path) -> dict[str, Any]:
    """Carica e valida la struttura generale del JSON."""

    try:
        with config_path.open(
            "r",
            encoding="utf-8",
        ) as config_file:
            config = json.load(config_file)

    except FileNotFoundError as error:
        raise ReleaseDownloaderError(
            "File di configurazione non trovato: "
            f"{config_path}"
        ) from error

    except json.JSONDecodeError as error:
        raise ReleaseDownloaderError(
            f"JSON non valido in {config_path}: {error}"
        ) from error

    if not isinstance(config, dict):
        raise ReleaseDownloaderError(
            "La radice del file JSON deve essere un oggetto."
        )

    if not isinstance(config.get("software"), list):
        raise ReleaseDownloaderError(
            "Il JSON deve contenere una proprietà "
            "'software' di tipo lista."
        )

    return config


def save_config_atomically(
    config_path: Path,
    config: dict[str, Any],
) -> None:
    """Aggiorna il JSON usando un file temporaneo."""

    config_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=config_path.name + ".",
        suffix=".tmp",
        dir=config_path.parent,
        text=True,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(
            file_descriptor,
            "w",
            encoding="utf-8",
        ) as temporary_file:
            json.dump(
                config,
                temporary_file,
                indent=2,
                ensure_ascii=False,
            )

            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        if config_path.exists():
            shutil.copymode(
                config_path,
                temporary_path,
            )

        temporary_path.replace(config_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def validate_software_entry(
    software: dict[str, Any],
) -> None:
    """Valida una voce della lista software."""

    required_fields = {
        "name",
        "provider",
        "repository_url",
        "current_version",
    }

    missing_fields = required_fields - software.keys()

    if missing_fields:
        raise ReleaseDownloaderError(
            "Campi mancanti nella configurazione: "
            + ", ".join(sorted(missing_fields))
        )

    for field_name in required_fields:
        if not str(software[field_name]).strip():
            raise ReleaseDownloaderError(
                f"Il campo '{field_name}' non può essere vuoto."
            )

    filters = software.get("filters", {})

    if filters is not None and not isinstance(filters, dict):
        raise ReleaseDownloaderError(
            "Il campo 'filters' deve essere un oggetto JSON."
        )


def process_software(
    software: dict[str, Any],
    provider: ReleaseProvider,
    download_directory: Path,
    confirm_before_download: bool,
    assume_yes: bool,
    check_only: bool,
    max_pages: int,
) -> bool:
    """
    Controlla e, se richiesto, scarica un aggiornamento.

    Restituisce True solamente se il download è riuscito e la voce
    del JSON deve essere aggiornata.
    """

    validate_software_entry(software)

    name = str(software["name"]).strip()
    current_version = str(
        software["current_version"]
    ).strip()

    repository_url = str(
        software["repository_url"]
    ).strip()

    filters = software.get("filters") or {}

    print(f"\n{name}")
    print(f"  Provider: {software['provider']}")
    print(f"  Versione configurata: {current_version}")

    releases = provider.list_releases(
        repository_url=repository_url,
        max_pages=max_pages,
    )

    if not releases:
        print("  Il repository non contiene release.")
        return False

    latest = find_latest_allowed_release(
        releases,
        filters,
    )

    if latest is None:
        print("  Nessuna release compatibile con i filtri.")
        return False

    print(f"  Ultima release valida: {latest.tag_name}")

    if latest.published_at:
        print(f"  Pubblicata: {latest.published_at}")

    if not release_is_newer(
        latest=latest,
        current_version=current_version,
        ordered_releases=releases,
        filters=filters,
    ):
        print("  Il software è già aggiornato.")
        return False

    print("  È disponibile una nuova versione.")

    if latest.html_url:
        print(f"  Pagina release: {latest.html_url}")

    if check_only:
        return False

    asset = select_asset(latest, filters)

    if asset is None:
        if bool(filters.get("download_source_zip", False)):
            if not latest.source_zip_url:
                raise ReleaseDownloaderError(
                    f"{name}: archivio sorgente ZIP "
                    "non disponibile."
                )

            filename = safe_filename(
                f"{name}-{latest.tag_name}-source.zip"
            )

            download_url = latest.source_zip_url

        else:
            available_assets = ", ".join(
                item.name
                for item in latest.assets
            )

            if not available_assets:
                available_assets = "nessuno"

            raise ReleaseDownloaderError(
                f"{name}: nessun asset corrisponde ai filtri. "
                f"Asset disponibili: {available_assets}"
            )

    else:
        filename = safe_filename(asset.name)
        download_url = asset.download_url

    if not download_url:
        raise ReleaseDownloaderError(
            f"{name}: URL di download non disponibile."
        )

    software_directory = (
        download_directory / safe_filename(name)
    )

    destination = software_directory / filename

    print(f"  Asset: {filename}")
    print(f"  Destinazione: {destination}")

    if (
        confirm_before_download
        and not ask_confirmation(
            f"Scaricare {name} {latest.tag_name}?",
            assume_yes=assume_yes,
        )
    ):
        print("  Download annullato.")
        return False

    provider.download(download_url, destination)

    if (
        not destination.is_file()
        or destination.stat().st_size == 0
    ):
        raise ReleaseDownloaderError(
            f"{name}: il file scaricato è assente o vuoto."
        )

    print(f"  Download completato: {destination}")

    # Conserva il tag esatto pubblicato dal provider.
    software["current_version"] = latest.tag_name

    return True


def parse_arguments() -> argparse.Namespace:
    """Definisce gli argomenti della riga di comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Controlla e scarica nuove release software"
        )
            )
    parser.add_argument(
        "--config",
        default="software.json",
        help=(
            "File JSON di configurazione. "
            "Default: software.json"
        ),
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Controlla gli aggiornamenti senza scaricare "
            "e senza modificare il JSON."
        ),
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Risponde automaticamente sì alle conferme."
        ),
    )

    return parser.parse_args()


def main() -> int:
    """Punto di ingresso dell'applicazione."""

    arguments = parse_arguments()

    config_path = Path(
        arguments.config
    ).expanduser().resolve()

    try:
        config = load_config(config_path)
    except ReleaseDownloaderError as error:
        print(f"ERRORE: {error}", file=sys.stderr)
        return 1

    base_directory = config_path.parent

    configured_download_directory = Path(
        config.get(
            "download_directory",
            "./downloads",
        )
    ).expanduser()

    if configured_download_directory.is_absolute():
        download_directory = (
            configured_download_directory.resolve()
        )
    else:
        download_directory = (
            base_directory
            / configured_download_directory
        ).resolve()

    max_pages_value = config.get(
        "max_release_pages",
        DEFAULT_MAX_PAGES,
    )

    try:
        max_pages = int(max_pages_value)
    except (TypeError, ValueError):
        print(
            "ERRORE: max_release_pages deve essere "
            "un numero intero.",
            file=sys.stderr,
        )
        return 1

    if max_pages < 1 or max_pages > 100:
        print(
            "ERRORE: max_release_pages deve essere "
            "compreso tra 1 e 100.",
            file=sys.stderr,
        )
        return 1

    providers: dict[str, ReleaseProvider] = {
        "github": GitHubProvider(
            token=os.getenv("GITHUB_TOKEN")
        ),
        "gitlab": GitLabProvider(
            token=os.getenv("GITLAB_TOKEN"),
            job_token=os.getenv("CI_JOB_TOKEN"),
        ),
    }

    confirm_before_download = bool(
        config.get(
            "confirm_before_download",
            True,
        )
    )

    confirm_before_update = bool(
        config.get(
            "confirm_before_update",
            True,
        )
    )

    updated_entries = 0
    errors = 0

    for software in config["software"]:
        if not isinstance(software, dict):
            errors += 1

            print(
                "\nERRORE: ogni elemento di 'software' "
                "deve essere un oggetto JSON.",
                file=sys.stderr,
            )

            continue

        software_name = str(
            software.get(
                "name",
                "software sconosciuto",
            )
        )

        try:
            provider_name = str(
                software.get("provider", "")
            ).strip().lower()

            provider = providers.get(provider_name)

            if provider is None:
                supported = ", ".join(
                    sorted(providers)
                )

                raise ReleaseDownloaderError(
                    f"Provider non supportato: "
                    f"'{provider_name}'. "
                    f"Provider disponibili: {supported}."
                )

            updated = process_software(
                software=software,
                provider=provider,
                download_directory=download_directory,
                confirm_before_download=(
                    confirm_before_download
                ),
                assume_yes=arguments.yes,
                check_only=arguments.check_only,
                max_pages=max_pages,
            )

            if updated:
                updated_entries += 1

        except (
            ReleaseDownloaderError,
            requests.RequestException,
            OSError,
            re.error,
        ) as error:
            errors += 1

            print(
                f"\nERRORE [{software_name}]: {error}",
                file=sys.stderr,
            )

    if updated_entries > 0 and not arguments.check_only:
        should_update_config = True

        if confirm_before_update:
            should_update_config = ask_confirmation(
                (
                    f"Aggiornare {config_path.name} con "
                    f"{updated_entries} nuove versioni?"
                ),
                assume_yes=arguments.yes,
            )

        if should_update_config:
            try:
                save_config_atomically(
                    config_path,
                    config,
                )

                print(
                    "\nConfigurazione aggiornata: "
                    f"{config_path}"
                )

            except OSError as error:
                errors += 1

                print(
                    "\nERRORE durante l'aggiornamento "
                    f"del JSON: {error}",
                    file=sys.stderr,
                )

        else:
            print(
                "\nIl JSON non è stato modificato. "
                "I file scaricati sono stati conservati."
            )

    elif updated_entries == 0:
        print("\nNessun aggiornamento da registrare.")

    if errors:
        print(
            f"Operazione completata con {errors} errore/i."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
