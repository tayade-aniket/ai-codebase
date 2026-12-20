"""Central application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve paths relative to the repository root so commands work from any cwd.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Supported source file extensions mapped to normalized language names.
DEFAULT_SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".h": "cpp",
    ".go": "go",
    ".html": "html",
    ".css": "css",
    ".json": "json",
    ".md": "markdown",
}

# Directory names excluded during repository scanning.
DEFAULT_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
        "out",
        "target",
        ".next",
        ".nuxt",
        "coverage",
        "htmlcov",
        "vendor",
        ".idea",
        ".vscode",
    }
)

# Common lock, minified, or compiled file suffixes excluded from indexing.
DEFAULT_EXCLUDED_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "Pipfile.lock",
        "Cargo.lock",
        "composer.lock",
    }
)

DEFAULT_EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".min.js",
    ".min.css",
    ".bundle.js",
    ".map",
    ".pyc",
    ".pyo",
    ".class",
    ".o",
    ".so",
    ".dll",
    ".exe",
)

# Declared dependency manifests inspected for repository summaries.
SUPPORTED_DEPENDENCY_FILES: tuple[str, ...] = (
    "requirements.txt",
    "pyproject.toml",
    "package.json",
    "pom.xml",
    "go.mod",
)


class Settings(BaseSettings):
    """Application settings with safe defaults and .env overrides."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "AI Codebase Assistant"
    app_env: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    # --- API & Frontend ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    backend_url: str = "http://127.0.0.1:8000"

    # --- Local Storage Paths ---
    storage_dir: Path = PROJECT_ROOT / "storage"
    data_dir: Path = PROJECT_ROOT / "data"
    reports_dir: Path = PROJECT_ROOT / "reports"

    # --- Mistral LLM (Backend Only) ---
    mistral_api_key: str = Field(default="", repr=False)
    mistral_model: str = "mistral-small-latest"
    mistral_timeout_seconds: int = Field(default=60, ge=5, le=300)
    mistral_max_tokens: int = Field(default=1024, ge=64, le=8192)
    mistral_temperature: float = Field(default=0.2, ge=0.0, le=1.0)

    # --- Embeddings ---
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    # --- Retrieval ---
    top_k_default: int = Field(default=5, ge=1, le=25)
    min_similarity_score: float = Field(default=0.25, ge=-1.0, le=1.0)

    # --- Chunking ---
    max_chunk_lines: int = Field(default=120, ge=20, le=500)
    chunk_overlap_lines: int = Field(default=20, ge=0, le=100)
    min_chunk_chars: int = Field(default=20, ge=1, le=500)

    # --- Repository Ingestion & Security Limits ---
    max_zip_size_mb: int = Field(default=25, ge=1, le=200)
    max_extracted_size_mb: int = Field(default=100, ge=1, le=500)
    max_file_count: int = Field(default=2000, ge=1, le=20000)
    max_file_size_kb: int = Field(default=500, ge=1, le=5000)
    request_timeout_seconds: int = Field(default=30, ge=5, le=120)

    @property
    def indexes_dir(self) -> Path:
        """Directory holding persisted FAISS index files."""
        return self.storage_dir / "indexes"

    @property
    def metadata_dir(self) -> Path:
        """Directory holding JSON chunk and repository metadata."""
        return self.storage_dir / "metadata"

    @property
    def repositories_dir(self) -> Path:
        """Directory holding safely extracted repository workspaces."""
        return self.storage_dir / "repositories"

    @property
    def sample_repositories_dir(self) -> Path:
        """Directory containing small local repositories for tests/demos."""
        return self.data_dir / "sample_repositories"

    @property
    def evaluation_dir(self) -> Path:
        """Directory containing evaluation questions and labels."""
        return self.data_dir / "evaluation"

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_zip_size_bytes(self) -> int:
        """Maximum accepted archive upload size in bytes."""
        return self.max_zip_size_mb * 1024 * 1024

    @property
    def max_extracted_size_bytes(self) -> int:
        """Maximum total extracted repository size in bytes."""
        return self.max_extracted_size_mb * 1024 * 1024

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum size of an individual source file to index."""
        return self.max_file_size_kb * 1024

    @property
    def is_mistral_configured(self) -> bool:
        """Return True when a non-placeholder Mistral API key is set."""
        key = self.mistral_api_key.strip()
        return bool(key) and key != "your_mistral_api_key_here"

    def ensure_directories(self) -> None:
        """Create required local storage and data directories if missing."""
        for directory in (
            self.indexes_dir,
            self.metadata_dir,
            self.repositories_dir,
            self.sample_repositories_dir,
            self.evaluation_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for reuse across the application."""
    settings = Settings()
    settings.ensure_directories()
    return settings
