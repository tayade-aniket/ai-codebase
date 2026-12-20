"""Tests for repository file discovery, filtering, duplicate detection, and summary."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.schemas.repository import FileStatus
from app.services.file_scanner import save_repository_summary, scan_repository


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    return Settings(
        storage_dir=tmp_path / "storage",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
        **overrides,
    )


def test_scan_filters_supported_excluded_and_binary_files(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    (repo / "src").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / "build").mkdir()

    # Supported files
    (repo / "src" / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    (repo / "src" / "helper.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo Repo\n", encoding="utf-8")
    (repo / "package.json").write_text('{"name": "demo"}\n', encoding="utf-8")

    # Dependency file with non-source extension (still flagged in dependency_files)
    (repo / "requirements.txt").write_text("fastapi>=0.115\n", encoding="utf-8")

    # Excluded files/dirs
    (repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / "node_modules" / "pkg" / "index.js").write_text("module.exports = {};\n", encoding="utf-8")
    (repo / "build" / "out.js").write_text("var a=1;\n", encoding="utf-8")
    (repo / "package-lock.json").write_text("{}", encoding="utf-8")
    (repo / "src" / "vendor.min.js").write_text("var x=1;", encoding="utf-8")
    (repo / "src" / "notes.txt").write_text("plain text\n", encoding="utf-8")
    (repo / "src" / "fake.py").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (repo / "src" / "empty.py").write_text("   \n\n", encoding="utf-8")

    summary = scan_repository(repo, settings=_make_settings(tmp_path))

    supported_paths = {f.file_path for f in summary.supported_files}
    assert supported_paths == {"README.md", "package.json", "src/app.py", "src/helper.ts"}
    assert summary.languages == {"python": 1, "typescript": 1, "markdown": 1, "json": 1}
    assert summary.dependency_files == ["package.json", "requirements.txt"]
    assert summary.total_source_lines == 5
    assert "src" in summary.important_directories

    statuses = {f.file_path: f.status for f in summary.excluded_files}
    assert statuses[".git/"] == FileStatus.EXCLUDED_DIR
    assert statuses["node_modules/"] == FileStatus.EXCLUDED_DIR
    assert statuses["build/"] == FileStatus.EXCLUDED_DIR
    assert statuses["package-lock.json"] == FileStatus.EXCLUDED_FILENAME
    assert statuses["src/vendor.min.js"] == FileStatus.EXCLUDED_SUFFIX
    assert statuses["src/notes.txt"] == FileStatus.EXCLUDED_UNSUPPORTED_EXT
    assert statuses["src/fake.py"] == FileStatus.EXCLUDED_BINARY
    assert statuses["src/empty.py"] == FileStatus.EXCLUDED_EMPTY


def test_scan_respects_gitignore_patterns(tmp_path: Path) -> None:
    repo = tmp_path / "ignored_repo"
    (repo / "generated").mkdir(parents=True)
    (repo / ".gitignore").write_text(
        "# Ignore generated outputs and local config\ngenerated/\n*.secret.py\n/local.json\n",
        encoding="utf-8",
    )
    (repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / "config.secret.py").write_text("TOKEN = 'x'\n", encoding="utf-8")
    (repo / "local.json").write_text("{}\n", encoding="utf-8")
    (repo / "generated" / "schema.py").write_text("class Auto: pass\n", encoding="utf-8")

    summary = scan_repository(repo, settings=_make_settings(tmp_path))

    assert [f.file_path for f in summary.supported_files] == ["main.py"]
    statuses = {f.file_path: f.status for f in summary.excluded_files}
    assert statuses["generated/"] == FileStatus.EXCLUDED_GITIGNORE
    assert statuses["config.secret.py"] == FileStatus.EXCLUDED_GITIGNORE
    assert statuses["local.json"] == FileStatus.EXCLUDED_GITIGNORE


def test_scan_enforces_file_size_limit(tmp_path: Path) -> None:
    repo = tmp_path / "size_repo"
    repo.mkdir()
    (repo / "small.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "large.py").write_text("a = '1'\n" * 500, encoding="utf-8")

    summary = scan_repository(repo, settings=_make_settings(tmp_path, max_file_size_kb=1))

    assert [f.file_path for f in summary.supported_files] == ["small.py"]
    excluded_map = {f.file_path: f.status for f in summary.excluded_files}
    assert excluded_map["large.py"] == FileStatus.EXCLUDED_SIZE


def test_scan_detects_duplicate_files(tmp_path: Path) -> None:
    repo = tmp_path / "dup_repo"
    repo.mkdir()
    content = "def shared():\n    return 42\n"
    (repo / "a_original.py").write_text(content, encoding="utf-8")
    (repo / "b_copy.py").write_text(content, encoding="utf-8")

    summary = scan_repository(repo, settings=_make_settings(tmp_path))

    assert summary.supported_file_count == 1
    assert summary.duplicate_file_count == 1
    assert summary.supported_files[0].file_path == "a_original.py"
    assert summary.excluded_files[0].file_path == "b_copy.py"
    assert summary.excluded_files[0].status == FileStatus.EXCLUDED_DUPLICATE


def test_scan_empty_directory(tmp_path: Path) -> None:
    repo = tmp_path / "empty_repo"
    repo.mkdir()

    summary = scan_repository(repo, settings=_make_settings(tmp_path))

    assert summary.total_files_discovered == 0
    assert summary.supported_file_count == 0
    assert summary.total_source_lines == 0


def test_save_repository_summary_writes_json(tmp_path: Path) -> None:
    repo = tmp_path / "persist_repo"
    repo.mkdir()
    (repo / "main.py").write_text("x = 1\n", encoding="utf-8")

    settings = _make_settings(tmp_path)
    summary = scan_repository(repo, repo_id="persist-123", settings=settings)
    output_path = save_repository_summary(summary, settings=settings)

    assert output_path.is_file()
    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["repo_id"] == "persist-123"
    assert loaded["supported_file_count"] == 1
