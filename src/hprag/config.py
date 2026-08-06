"""Central configuration, loaded from environment / .env.

Embeddings run on Gemini (Claude has no embedding API). Build-time generation
(the one-time character-graph extraction) uses the owner's key from here;
runtime Q&A generation is bring-your-own-key, supplied per-request in the app.
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Embeddings (Gemini)
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # Vector + graph store (Supabase)
    supabase_url: str = ""
    supabase_key: str = ""

    # Build-time generation (graph extraction). Runtime Q&A is BYOK.
    generation_provider: str = "anthropic"
    extraction_model: str = "claude-haiku-4-5"
    anthropic_api_key: str = ""

    # Local-testing convenience only: pre-fill the owner's Gemini key in the app
    # so you don't paste it each run. Keep this OUT of the deployed app's secrets.
    hprag_prefill: bool = False

    @property
    def pdf_path(self) -> Path:
        return _ROOT / "data" / "raw" / "harrypotter.pdf"


settings = Settings()
