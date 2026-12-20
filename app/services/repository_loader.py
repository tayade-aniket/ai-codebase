"""Repository acquisition from public GitHub URLs and uploaded ZIP archives."""

from __future__ import annotations

import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import httpx

from app.config import Settings, get_settings
from app.schemas.repository import LoadedRepository, RepositorySourceType
from app.utils.file_validation import is_valid_zip_file
from app.utils.path_security import (
    PathSecurityError,
    find_repository_root,
    safe_extract_zip,
    sanitize_repo_id,
)

GITHUB_OWNER_REPO_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")
DOWNLOAD_CHUNK_SIZE = 64 * 1024  # 64 KiB


class RepositoryLoadError(Exception):
    """Base error for repository acquisition and validation failures."""


class InvalidGitHubURLError(RepositoryLoadError):
    """Raised when a supplied GitHub URL is malformed or unsupported."""


class RepositoryNotFoundError(RepositoryLoadError):
    """Raised when a public GitHub repository does not exist or is private."""


class GitHubRateLimitError(RepositoryLoadError):
    """Raised when GitHub API rate limits block repository download."""


class ArchiveValidationError(RepositoryLoadError):
    """Raised when a ZIP archive is invalid, oversized, or unsafe."""


class EmptyRepositoryError(RepositoryLoadError):
    """Raised when a loaded repository contains no files."""


def parse_github_url(url: str) -> tuple[str, str]:
    """Validate a public GitHub repository URL and return ``(owner, repo)``.

    Accepts ``https://github.com/<owner>/<repo>`` with optional trailing slash
    or ``.git`` suffix. Rejects non-HTTPS schemes, other hosts, embedded
    credentials, query parameters, fragments, and non-repository subpaths.
    """
    cleaned = url.strip()
    if not cleaned:
        raise InvalidGitHubURLError("GitHub repository URL cannot be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme != "https":
        raise InvalidGitHubURLError("Only HTTPS GitHub URLs are supported (e.g., https://github.com/owner/repo).")

    if parsed.username or parsed.password:
        raise InvalidGitHubURLError("Credentials in GitHub URLs are not allowed.")

    if parsed.hostname not in {"github.com", "www.github.com"}:
        raise InvalidGitHubURLError("URL must point to github.com.")

    if parsed.query or parsed.fragment:
        raise InvalidGitHubURLError("Please provide the base repository URL without query parameters or fragments.")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) != 2:
        raise InvalidGitHubURLError(
            "Expected a GitHub repository URL in the format https://github.com/<owner>/<repo>."
        )

    owner, repo = segments[0], segments[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        raise InvalidGitHubURLError("Repository owner and name cannot be empty.")

    if not GITHUB_OWNER_REPO_PATTERN.match(owner) or not GITHUB_OWNER_REPO_PATTERN.match(repo):
        raise InvalidGitHubURLError(f"Invalid GitHub owner or repository name: {owner}/{repo}.")

    if owner in {"..", "."} or repo in {"..", "."}:
        raise InvalidGitHubURLError("Invalid path segment in GitHub repository URL.")

    return owner, repo


def _stream_download_to_file(
    response: httpx.Response,
    destination: Path,
    max_size_bytes: int,
) -> int:
    """Stream an HTTP response to ``destination`` while enforcing a byte cap."""
    content_length = response.headers.get("Content-Length")
    if content_length and content_length.isdigit() and int(content_length) > max_size_bytes:
        raise ArchiveValidationError(
            f"Repository archive exceeds maximum allowed size ({max_size_bytes // (1024 * 1024)} MB)."
        )

    total_bytes = 0
    with open(destination, mode="wb") as handle:
        for chunk in response.iter_bytes(chunk_size=DOWNLOAD_CHUNK_SIZE):
            total_bytes += len(chunk)
            if total_bytes > max_size_bytes:
                raise ArchiveValidationError(
                    f"Repository archive exceeds maximum allowed size ({max_size_bytes // (1024 * 1024)} MB)."
                )
            handle.write(chunk)
    return total_bytes


def download_github_repository(
    url: str,
    settings: Settings | None = None,
    client: httpx.Client | None = None,
) -> LoadedRepository:
    """Download and safely extract a public GitHub repository zipball."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    owner, repo = parse_github_url(url)
    repo_id = sanitize_repo_id(f"{owner}-{repo}", unique_hint=f"github:{owner}/{repo}".lower())
    zipball_url = f"https://api.github.com/repos/{owner}/{repo}/zipball"
    extraction_base = cfg.repositories_dir / repo_id
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ai-codebase-assistant/0.1",
    }

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=httpx.Timeout(cfg.request_timeout_seconds),
        follow_redirects=True,
    )

    temp_zip_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as temp_file:
            temp_zip_path = Path(temp_file.name)

        try:
            with http_client.stream("GET", zipball_url, headers=headers) as response:
                if response.status_code == 404:
                    raise RepositoryNotFoundError(
                        f"Repository '{owner}/{repo}' was not found or is private. "
                        "Only public GitHub repositories are supported."
                    )

                if response.status_code == 429 or (
                    response.status_code == 403
                    and response.headers.get("X-RateLimit-Remaining") == "0"
                ):
                    raise GitHubRateLimitError(
                        "GitHub API rate limit exceeded. Please wait and try again later."
                    )

                if response.status_code == 403:
                    raise RepositoryNotFoundError(
                        f"Access to '{owner}/{repo}' was denied (HTTP 403). "
                        "It may be private or restricted."
                    )

                if response.status_code >= 400:
                    raise RepositoryLoadError(
                        f"Failed to download repository '{owner}/{repo}' (HTTP {response.status_code})."
                    )

                archive_size = _stream_download_to_file(
                    response,
                    temp_zip_path,
                    cfg.max_zip_size_bytes,
                )
        except httpx.TimeoutException as exc:
            raise RepositoryLoadError(
                f"Timed out while downloading '{owner}/{repo}'. Please try again."
            ) from exc
        except httpx.RequestError as exc:
            raise RepositoryLoadError(
                f"Network error while downloading '{owner}/{repo}': {exc}"
            ) from exc

        loaded = _extract_and_validate_zip(
            zip_path=temp_zip_path,
            extraction_base=extraction_base,
            repo_id=repo_id,
            repo_name=repo,
            source_type=RepositorySourceType.GITHUB_URL,
            source_reference=f"https://github.com/{owner}/{repo}",
            owner=owner,
            archive_size_bytes=archive_size,
            settings=cfg,
        )
        return loaded
    finally:
        if temp_zip_path and temp_zip_path.exists():
            temp_zip_path.unlink(missing_ok=True)
        if owns_client:
            http_client.close()


def load_zip_repository(
    zip_path: Path,
    display_name: str | None = None,
    settings: Settings | None = None,
) -> LoadedRepository:
    """Validate and safely extract a local ZIP archive containing a repository."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    if not zip_path.is_file():
        raise ArchiveValidationError("Uploaded archive file does not exist.")

    if zip_path.suffix.lower() != ".zip":
        raise ArchiveValidationError("Only .zip archives are supported.")

    archive_size = zip_path.stat().st_size
    if archive_size == 0:
        raise ArchiveValidationError("Uploaded ZIP archive is empty.")

    if archive_size > cfg.max_zip_size_bytes:
        raise ArchiveValidationError(
            f"Uploaded archive exceeds maximum allowed size ({cfg.max_zip_size_mb} MB)."
        )

    repo_name = (display_name or zip_path.stem).strip() or "uploaded-repository"
    repo_id = sanitize_repo_id(repo_name, unique_hint=f"zip:{repo_name}:{archive_size}")
    extraction_base = cfg.repositories_dir / repo_id

    return _extract_and_validate_zip(
        zip_path=zip_path,
        extraction_base=extraction_base,
        repo_id=repo_id,
        repo_name=repo_name,
        source_type=RepositorySourceType.ZIP_UPLOAD,
        source_reference=zip_path.name,
        owner=None,
        archive_size_bytes=archive_size,
        settings=cfg,
    )


def _extract_and_validate_zip(
    zip_path: Path,
    extraction_base: Path,
    repo_id: str,
    repo_name: str,
    source_type: RepositorySourceType,
    source_reference: str,
    owner: str | None,
    archive_size_bytes: int,
    settings: Settings,
) -> LoadedRepository:
    """Validate ZIP structure, safely extract files, and reject empty repositories."""
    if not is_valid_zip_file(zip_path):
        raise ArchiveValidationError("The file is not a valid or readable ZIP archive.")

    try:
        file_count, extracted_bytes = safe_extract_zip(
            zip_path=zip_path,
            target_dir=extraction_base,
            max_file_count=settings.max_file_count,
            max_extracted_size_bytes=settings.max_extracted_size_bytes,
        )
    except (PathSecurityError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        raise ArchiveValidationError(f"Archive failed safety validation: {exc}") from exc
    except OSError as exc:
        raise ArchiveValidationError(f"Could not extract archive safely: {exc}") from exc

    if file_count == 0:
        shutil.rmtree(extraction_base, ignore_errors=True)
        raise EmptyRepositoryError("The repository archive contains no files.")

    repo_root = find_repository_root(extraction_base)
    return LoadedRepository(
        repo_id=repo_id,
        repo_name=repo_name,
        source_type=source_type,
        source_reference=source_reference,
        local_path=repo_root,
        owner=owner,
        archive_size_bytes=archive_size_bytes,
        extracted_file_count=file_count,
        extracted_size_bytes=extracted_bytes,
    )
