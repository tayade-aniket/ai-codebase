"""Smoke tests for Phase 1 application configuration."""

from pathlib import Path

from app.config import (
    DEFAULT_EXCLUDED_DIRS,
    DEFAULT_SUPPORTED_EXTENSIONS,
    PROJECT_ROOT,
    Settings,
)


def test_default_settings_load_cleanly() -> None:
    settings = Settings()
    assert settings.app_name == "AI Codebase Assistant"
    assert settings.embedding_model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.mistral_model == "mistral-small-latest"
    assert settings.top_k_default == 5
    assert ".py" in DEFAULT_SUPPORTED_EXTENSIONS
    assert ".git" in DEFAULT_EXCLUDED_DIRS
    assert "node_modules" in DEFAULT_EXCLUDED_DIRS


def test_size_limits_convert_to_bytes() -> None:
    settings = Settings(max_zip_size_mb=10, max_extracted_size_mb=50, max_file_size_kb=200)
    assert settings.max_zip_size_bytes == 10 * 1024 * 1024
    assert settings.max_extracted_size_bytes == 50 * 1024 * 1024
    assert settings.max_file_size_bytes == 200 * 1024


def test_cors_origins_parsing() -> None:
    settings = Settings(cors_origins="http://localhost:8501, http://127.0.0.1:8501 , ")
    assert settings.cors_origin_list == [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]


def test_ensure_directories_creates_expected_paths(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        data_dir=tmp_path / "data",
        reports_dir=tmp_path / "reports",
    )
    settings.ensure_directories()

    assert settings.indexes_dir.is_dir()
    assert settings.metadata_dir.is_dir()
    assert settings.repositories_dir.is_dir()
    assert settings.sample_repositories_dir.is_dir()
    assert settings.evaluation_dir.is_dir()
    assert settings.reports_dir.is_dir()


def test_placeholder_mistral_key_is_not_treated_as_configured() -> None:
    assert Settings(mistral_api_key="").is_mistral_configured is False
    assert Settings(mistral_api_key="your_mistral_api_key_here").is_mistral_configured is False
    assert Settings(mistral_api_key="test-key-value").is_mistral_configured is True


def test_api_key_is_hidden_in_repr() -> None:
    settings = Settings(mistral_api_key="super-secret-value")
    assert "super-secret-value" not in repr(settings)
    assert PROJECT_ROOT.exists()
