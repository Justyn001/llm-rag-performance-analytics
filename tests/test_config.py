"""
Smoke test — verifies that the project is set up correctly.

Run with: make test  (or: uv run pytest tests/ -v)
"""

import pytest

from src.config.models import (
    ALL_MODELS,
    CLOUD_MODELS,
    GEMMA_4_26B_A4B,
    GOOGLE_GEMMA_4_26B_A4B,
    GPT_OSS_20B,
    GROQ_GPT_OSS_20B,
    LOCAL_MODELS,
    ModelProvider,
)
from src.config.rag_config import (
    ALL_CHUNK_SIZES,
    RAG_CONFIGS,
    get_chunk_overlap,
)
from src.config.settings import Settings


class TestSettings:
    """Test that settings load correctly."""

    def test_settings_can_be_created(self):
        """Settings should initialize with defaults even without .env file."""
        settings = Settings()
        assert settings.qdrant_host == "localhost"
        assert settings.qdrant_port == 6333
        assert settings.log_level == "INFO"

    def test_qdrant_url_property(self):
        """Qdrant URL should be constructed from host and port."""
        settings = Settings()
        assert settings.qdrant_url == "http://localhost:6333"


class TestModelConfig:
    """Test that model configurations are correct."""

    def test_has_local_models(self):
        """We should have 2 local models (one per same-model pair)."""
        assert len(LOCAL_MODELS) == 2

    def test_has_cloud_models(self):
        """We should have 2 cloud models (one per same-model pair)."""
        assert len(CLOUD_MODELS) == 2

    def test_all_models_total(self):
        """Total should be 4 models (2 local + 2 cloud)."""
        assert len(ALL_MODELS) == 4

    def test_local_models_use_ollama(self):
        """All local models should use Ollama provider."""
        for model in LOCAL_MODELS:
            assert model.provider == ModelProvider.OLLAMA
            assert model.is_local is True

    def test_cloud_models_are_not_local(self):
        """All cloud models should not be marked as local."""
        for model in CLOUD_MODELS:
            assert model.is_local is False

    def test_gpt_oss_pair(self):
        """GPT-OSS should be the same model locally and on Groq."""
        assert GPT_OSS_20B.provider == ModelProvider.OLLAMA
        assert GPT_OSS_20B.model_id == "gpt-oss:20b"
        assert GROQ_GPT_OSS_20B.provider == ModelProvider.GROQ
        assert GROQ_GPT_OSS_20B.model_id == "openai/gpt-oss-20b"
        assert GPT_OSS_20B.parameters == GROQ_GPT_OSS_20B.parameters

    def test_gemma_4_pair(self):
        """Gemma 4 26B A4B should be the same model locally and on Google."""
        assert GEMMA_4_26B_A4B.provider == ModelProvider.OLLAMA
        assert GEMMA_4_26B_A4B.model_id == "gemma4:26b-a4b-it-qat"
        assert GOOGLE_GEMMA_4_26B_A4B.provider == ModelProvider.GOOGLE
        assert GOOGLE_GEMMA_4_26B_A4B.model_id == "gemma-4-26b-a4b-it"
        assert GEMMA_4_26B_A4B.parameters == GOOGLE_GEMMA_4_26B_A4B.parameters

    def test_reasoning_is_aligned_within_pairs(self):
        """Local and cloud runs must use the same thinking mode."""
        assert GPT_OSS_20B.reasoning == GROQ_GPT_OSS_20B.reasoning == "low"
        assert GEMMA_4_26B_A4B.reasoning is False
        assert GOOGLE_GEMMA_4_26B_A4B.reasoning is False


class TestRAGConfig:
    """Test that retrieval configurations have a single source of truth."""

    def test_chunk_overlaps_match_configs(self):
        """Each chunk size must map to the overlap declared in RAG_CONFIGS."""
        assert [get_chunk_overlap(size) for size in ALL_CHUNK_SIZES] == [25, 50, 100]
        for config in RAG_CONFIGS:
            assert get_chunk_overlap(config.chunk_size) == config.chunk_overlap

    def test_unknown_chunk_size_raises(self):
        """Ingestion must not silently use a formula for unconfigured sizes."""
        with pytest.raises(ValueError, match="No RAG config uses chunk_size=300"):
            get_chunk_overlap(300)
