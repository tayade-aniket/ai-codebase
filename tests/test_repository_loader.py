"""Tests for GitHub URL validation, archive downloads, and safe ZIP extraction."""

from __future__ import annotations

import io
import stat
import zipfile
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.schemas.repository import RepositorySourceType
from app.services.repository_loader import (
    ArchiveValidationError,
    EmptyRepositoryError,
    GitHubRateLimitError,
    InvalidGitHubURLError,
    RepositoryLoadError,
    RepositoryNotFoundError,
    download_github_repository,
    load_zip_repository,
    parse_github_url,
)


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        storage_dir=tmp_path / "storage",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        **overrides,
    )


def _build_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buffer.getvalue()


def _write_zip(path: Path, entries: dict[str, bytes]) -> Path:
    path.write_bytes(_build_zip_bytes(entries))
    return path


# --- GitHub URL parsing ---


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/octocat/hello-world", ("octocat", "hello-world")),
        ("https://github.com/octocat/hello-world/", ("octocat", "hello-world")),
        ("https://github.com/octocat/hello-world.git", ("octocat", "hello-world")),
        ("https://www.github.com/fastapi/fastapi", ("fastapi", "fastapi")),
    ],
)
def test_parse_valid_github_urls(url: str, expected: tuple[str, str]) -> None:
    assert parse_github_url(url) == expected


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://github.com/octocat/hello-world",
        "https://gitlab.com/octocat/hello-world",
        "https://user:pass@github.com/octocat/hello-world",
        "https://github.com/octocat",
        "https://github.com/octocat/hello-world/issues/1",
        "https://github.com/octocat/hello-world?tab=readme",
        "https://github.com/octocat/hello-world#readme",
        "not-a-url",
    ],
)
def test_parse_invalid_github_urls(bad_url: str) -> None:
    with pytest.raises(InvalidGitHubURLError):
        parse_github_url(bad_url)


# --- GitHub download (mocked HTTP transport, zero network calls) ---


def test_download_github_repository_success_unwraps_root(tmp_path: Path) -> None:
    payload = _build_zip_bytes(
        {
            "octocat-demo-abc123/README.md": b"# Demo\n",
            "octocat-demo-abc123/app/main.py": b"print('hi')\n",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.github.com/repos/octocat/demo/zipball"
        return httpx.Response(200, content=payload, headers={"Content-Type": "application/zip"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        loaded = download_github_repository(
            "https://github.com/octocat/demo",
            settings=_make_settings(tmp_path),
            client=client,
        )
    finally:
        client.close()

    assert loaded.source_type == RepositorySourceType.GITHUB_URL
    assert loaded.owner == "octocat"
    assert loaded.repo_name == "demo"
    assert loaded.extracted_file_count == 2
    assert (loaded.local_path / "README.md").is_file()
    assert (loaded.local_path / "app" / "main.py").is_file()


def test_download_github_repository_not_found(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"message": "Not Found"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(RepositoryNotFoundError):
            download_github_repository(
                "https://github.com/octocat/missing-repo",
                settings=_make_settings(tmp_path),
                client=client,
            )
    finally:
        client.close()


def test_download_github_repository_rate_limit(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, headers={"X-RateLimit-Remaining": "0"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(GitHubRateLimitError):
            download_github_repository(
                "https://github.com/octocat/demo",
                settings=_make_settings(tmp_path),
                client=client,
            )
    finally:
        client.close()


def test_download_github_repository_timeout(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(RepositoryLoadError, match="Timed out"):
            download_github_repository(
                "https://github.com/octocat/demo",
                settings=_make_settings(tmp_path),
                client=client,
            )
    finally:
        client.close()


# --- ZIP loading & security validation ---


def test_load_valid_zip_repository(tmp_path: Path) -> None:
    zip_path = _write_zip(
        tmp_path / "sample.zip",
        {
            "sample/main.py": b"def hello():\n    return 'world'\n",
            "sample/README.md": b"# Sample\n",
        },
    )

    loaded = load_zip_repository(zip_path, settings=_make_settings(tmp_path))
    assert loaded.source_type == RepositorySourceType.ZIP_UPLOAD
    assert loaded.repo_name == "sample"
    assert loaded.extracted_file_count == 2
    assert (loaded.local_path / "main.py").is_file()


def test_load_invalid_zip_rejected(tmp_path: Path) -> None:
    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_text("this is not a zip archive", encoding="utf-8")

    with pytest.raises(ArchiveValidationError, match="not a valid"):
        load_zip_repository(bad_zip, settings=_make_settings(tmp_path))


def test_zip_non_zip_extension_rejected(tmp_path: Path) -> None:
    other_file = tmp_path / "archive.tar"
    other_file.write_bytes(b"fake")

    with pytest.raises(ArchiveValidationError, match="Only .zip"):
        load_zip_repository(other_file, settings=_make_settings(tmp_path))


def test_zip_path_traversal_rejected(tmp_path: Path) -> None:
    evil_zip = _write_zip(tmp_path / "evil.zip", {"../escape.py": b"print('pwn')"})

    with pytest.raises(ArchiveValidationError, match="Path traversal"):
        load_zip_repository(evil_zip, settings=_make_settings(tmp_path))

    assert not (tmp_path / "escape.py").exists()


def test_zip_absolute_path_rejected(tmp_path: Path) -> None:
    evil_zip = _write_zip(tmp_path / "abs.zip", {"/etc/passwd": b"root"})

    with pytest.raises(ArchiveValidationError, match="Absolute path"):
        load_zip_repository(evil_zip, settings=_make_settings(tmp_path))


def test_zip_windows_drive_path_rejected(tmp_path: Path) -> None:
    evil_zip = _write_zip(tmp_path / "drive.zip", {"C:\\Windows\\evil.py": b"x = 1"})

    with pytest.raises(ArchiveValidationError, match="Absolute path"):
        load_zip_repository(evil_zip, settings=_make_settings(tmp_path))


def test_zip_symlink_entry_rejected(tmp_path: Path) -> None:
    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, mode="w") as zf:
        info = zipfile.ZipInfo("link.py")
        info.create_system = 3  # Unix
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ArchiveValidationError, match="Symbolic link"):
        load_zip_repository(symlink_zip, settings=_make_settings(tmp_path))


def test_zip_archive_size_limit_rejected(tmp_path: Path) -> None:
    zip_path = tmp_path / "big.zip"
    # Write > 1 MB of incompressible bytes so the archive exceeds max_zip_size_mb=1.
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("blob.bin", b"x" * (1024 * 1024 + 100))

    with pytest.raises(ArchiveValidationError, match="maximum allowed size"):
        load_zip_repository(zip_path, settings=_make_settings(tmp_path, max_zip_size_mb=1))


def test_zip_extracted_size_limit_blocks_zip_bomb(tmp_path: Path) -> None:
    zip_path = tmp_path / "bomb.zip"
    # Highly compressible content: small archive (<1 MB) that extracts to >1 MB.
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("huge.txt", b"a" * (2 * 1024 * 1024))

    with pytest.raises(ArchiveValidationError, match="extracted size"):
        load_zip_repository(
            zip_path,
            settings=_make_settings(tmp_path, max_zip_size_mb=1, max_extracted_size_mb=1),
        )


def test_zip_file_count_limit_rejected(tmp_path: Path) -> None:
    entries = {f"file_{i}.py": b"x = 1\n" for i in range(5)}
    zip_path = _write_zip(tmp_path / "many.zip", entries)

    with pytest.raises(ArchiveValidationError, match="maximum allowed file count"):
        load_zip_repository(zip_path, settings=_make_settings(tmp_path, max_file_count=3))


def test_empty_zip_repository_rejected(tmp_path: Path) -> None:
    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, mode="w"):
        pass

    with pytest.raises(EmptyRepositoryError):
        load_zip_repository(empty_zip, settings=_make_settings(tmp_path))
