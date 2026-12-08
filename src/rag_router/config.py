"""Configuration loader and strongly-typed platform settings."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.toml"


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    timeout_seconds: float = 60.0
    fast_model: str = "llama3.2:3b"
    strong_model: str = "qwen2.5:7b"
    judge_model: str = "qwen2.5:7b"
    temperature: float = 0.1
    max_tokens: int = 512


class EmbeddingsConfig(BaseModel):
    model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    device: str = "auto"


class RetrievalConfig(BaseModel):
    chunk_size: int = 400
    chunk_overlap: int = 60
    bm25_top_k: int = 20
    dense_top_k: int = 20
    rrf_k: int = 60
    rerank_top_k: int = 5


class CacheConfig(BaseModel):
    enabled: bool = True
    similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    ttl_seconds: int = Field(default=86400, ge=0)
    max_entries: int = Field(default=5000, ge=1)


class RouterConfig(BaseModel):
    enabled: bool = True
    complexity_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    default_prompt_version: str = "rag_qa_v2_strict"


class StorageConfig(BaseModel):
    sqlite_path: str = "data/telemetry.db"
    index_dir: str = "data/index"
    corpus_dir: str = "data/corpus"


class TierPricing(BaseModel):
    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)


class PricingConfig(BaseModel):
    fast: TierPricing = Field(default_factory=lambda: TierPricing(input_per_1m_usd=0.10, output_per_1m_usd=0.40))
    strong: TierPricing = Field(default_factory=lambda: TierPricing(input_per_1m_usd=1.25, output_per_1m_usd=5.00))


class Settings(BaseModel):
    """Top-level validated platform configuration."""

    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    """Allow simple RAG_ROUTER_<SECTION>__<KEY> environment overrides."""
    prefix = "RAG_ROUTER_"
    for env_key, env_val in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        parts = env_key[len(prefix) :].lower().split("__", maxsplit=1)
        if len(parts) != 2:
            continue
        section, key = parts
        if section in raw and isinstance(raw[section], dict):
            raw[section][key] = env_val
    return raw


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load settings from TOML config file with environment variable overrides."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if path.exists():
        with path.open("rb") as f:
            raw: dict[str, Any] = tomllib.load(f)
    else:
        raw = {}
    raw = _apply_env_overrides(raw)
    return Settings.model_validate(raw)
