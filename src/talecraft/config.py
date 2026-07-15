"""Central configuration, loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://localhost:5432/talecraft"

    # Local LLM inference (Ollama). Model tiers: a mid-size model for
    # narration/dialogue/compilation, a small one for the per-turn fast paths.
    ollama_host: str = "http://localhost:11434"
    model_primary: str = "qwen2.5:14b"
    model_fast: str = "qwen2.5:3b"
    llm_num_ctx: int = 16384
    llm_temperature: float = 0.7

    # Embeddings (local, sentence-transformers)
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # Voice loop (Phase 5)
    whisper_model: str = "distil-small.en"
    whisper_compute_type: str = "int8"
    tts_voice_default: str = "bm_george"  # narrator

    # Observability (Phase 6, optional)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


@lru_cache
def settings() -> Settings:
    return Settings()
