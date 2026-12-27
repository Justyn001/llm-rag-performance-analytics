"""
Tests for the RAG pipeline components.
"""

from types import SimpleNamespace

import pytest

from src.config.models import (
    ALL_MODELS,
    GEMMA_4_26B_A4B,
    GOOGLE_GEMMA_4_26B_A4B,
    GPT_OSS_20B,
    GROQ_GPT_OSS_20B,
    ModelProvider,
)
from src.config.rag_config import BASIC_512
from src.rag.pipeline import RAGPipeline
from src.rag.prompts import get_prompts


class TestPrompts:
    """Test prompt templates."""

    def test_english_prompts_exist(self):
        system, user = get_prompts("en")
        assert "context" in user.lower()
        assert "question" in user.lower()
        assert len(system) > 50

    def test_polish_prompts_exist(self):
        system, user = get_prompts("pl")
        assert "kontekst" in user.lower()
        assert "pytanie" in user.lower()
        assert len(system) > 50

    def test_user_prompt_has_placeholders(self):
        _, user_en = get_prompts("en")
        _, user_pl = get_prompts("pl")
        assert "{context}" in user_en
        assert "{question}" in user_en
        assert "{context}" in user_pl
        assert "{question}" in user_pl

    def test_default_is_english(self):
        system_default, _ = get_prompts()
        system_en, _ = get_prompts("en")
        assert system_default == system_en


class TestLLMProviderConfig:
    """Test that model configs are wired to correct providers."""

    def test_gpt_oss_local_uses_ollama(self):
        assert GPT_OSS_20B.provider == ModelProvider.OLLAMA
        assert GPT_OSS_20B.model_id == "gpt-oss:20b"

    def test_gemma_4_local_uses_ollama(self):
        assert GEMMA_4_26B_A4B.provider == ModelProvider.OLLAMA
        assert GEMMA_4_26B_A4B.model_id == "gemma4:26b-a4b-it-qat"

    def test_groq_gpt_oss_20b_uses_groq(self):
        assert GROQ_GPT_OSS_20B.provider == ModelProvider.GROQ
        assert GROQ_GPT_OSS_20B.model_id == "openai/gpt-oss-20b"

    def test_google_gemma_4_uses_google(self):
        assert GOOGLE_GEMMA_4_26B_A4B.provider == ModelProvider.GOOGLE
        assert GOOGLE_GEMMA_4_26B_A4B.model_id == "gemma-4-26b-a4b-it"

    def test_all_models_has_all(self):
        assert len(ALL_MODELS) == 4

    def test_local_models_are_local(self):
        for m in ALL_MODELS:
            if m.provider == ModelProvider.OLLAMA:
                assert m.is_local is True

    def test_cloud_models_are_not_local(self):
        for m in ALL_MODELS:
            if m.provider != ModelProvider.OLLAMA:
                assert m.is_local is False

    def test_quantization_metadata_is_present(self):
        for model in ALL_MODELS:
            assert model.quantization
        for model in ALL_MODELS:
            if model.provider == ModelProvider.OLLAMA:
                assert model.quantization != "provider-managed"


class _FakeSettings:
    ollama_host = "http://localhost:11434"
    groq_api_key = "test-key"
    google_api_key = "test-key"

    @staticmethod
    def has_groq() -> bool:
        return True

    @staticmethod
    def has_google() -> bool:
        return True


class TestProviderReasoning:
    """Test that thinking/reasoning settings are mapped correctly per provider."""

    @pytest.mark.parametrize(
        ("model", "expected"),
        [(GPT_OSS_20B, "low"), (GEMMA_4_26B_A4B, False)],
    )
    def test_ollama_passes_reasoning_and_context(self, monkeypatch, model, expected):
        captured = {}

        class FakeChatOllama:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr("langchain_ollama.ChatOllama", FakeChatOllama)
        monkeypatch.setattr("src.rag.llm_provider.get_settings", lambda: _FakeSettings())
        from src.rag.llm_provider import get_llm

        get_llm(model, max_tokens=1024, num_ctx=8192)

        assert captured["reasoning"] is expected
        assert captured["num_ctx"] == 8192

    def test_groq_uses_supported_reasoning_parameters(self, monkeypatch):
        captured = {}

        class FakeChatGroq:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr("langchain_groq.ChatGroq", FakeChatGroq)
        monkeypatch.setattr("src.rag.llm_provider.get_settings", lambda: _FakeSettings())
        from src.rag.llm_provider import get_llm

        get_llm(GROQ_GPT_OSS_20B, max_tokens=1024)

        assert "reasoning_format" not in captured
        assert captured["reasoning_effort"] == "low"
        assert captured["model_kwargs"] == {"include_reasoning": False}

    def test_google_maps_disabled_thinking_to_minimal(self, monkeypatch):
        captured = {}

        class FakeChatGoogle:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", FakeChatGoogle)
        monkeypatch.setattr("src.rag.llm_provider.get_settings", lambda: _FakeSettings())
        from src.rag.llm_provider import get_llm

        get_llm(GOOGLE_GEMMA_4_26B_A4B, max_tokens=1024)

        assert captured["thinking_level"] == "minimal"


class _FakeRetriever:
    def search(self, question: str, top_k: int = 5):
        return [SimpleNamespace(page_content="Paris is the capital.", metadata={"title": "France"})]


class _FlakyLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("429 rate limit")
        return SimpleNamespace(
            content="Paris",
            usage_metadata={"input_tokens": 12, "output_tokens": 3},
        )


class _BlockContentLLM:
    def invoke(self, messages):
        return SimpleNamespace(
            content=[
                {"type": "thinking", "thinking": "internal reasoning"},
                {"type": "text", "text": "Paris"},
            ],
            usage_metadata={"input_tokens": 10, "output_tokens": 1},
        )


def _pipeline_with_fakes(llm) -> RAGPipeline:
    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.model_config = GEMMA_4_26B_A4B
    pipeline.language = "en"
    pipeline.rag_config = BASIC_512
    pipeline.dataset = "wiki"
    pipeline.max_tokens = 1024
    pipeline.num_ctx = 8192
    pipeline.llm = llm
    pipeline.retriever = _FakeRetriever()
    pipeline.system_prompt, pipeline.user_prompt_template = get_prompts("en")
    return pipeline


def test_generation_time_excludes_retry_backoff(monkeypatch):
    # total_start, retrieval_start, retrieval_end,
    # failed_start, failed_end, success_start, success_end, total_end
    ticks = iter([0.0, 0.100, 0.120, 0.200, 0.300, 0.400, 0.500, 0.900])
    sleeps: list[float] = []

    monkeypatch.setattr("src.rag.pipeline.time.perf_counter", lambda: next(ticks))
    monkeypatch.setattr("src.rag.pipeline.time.sleep", sleeps.append)

    response = _pipeline_with_fakes(_FlakyLLM()).ask("What is the capital of France?")

    assert response.retrieval_time_ms == 20.0
    assert response.generation_time_ms == 100.0
    assert response.failed_attempt_time_ms == 100.0
    assert response.retry_backoff_time_ms == 2000.0
    assert response.retry_count == 1
    assert response.total_time_ms == 900.0
    assert response.tokens_per_second == 30.0
    assert response.max_tokens == 1024
    assert response.num_ctx == 8192
    assert sleeps == [2]


def test_pipeline_propagates_non_rate_limit_errors(monkeypatch):
    class _BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("model crashed")

    monkeypatch.setattr("src.rag.pipeline.time.perf_counter", lambda: 0.0)
    pipeline = _pipeline_with_fakes(_BrokenLLM())

    with pytest.raises(RuntimeError, match="model crashed"):
        pipeline.ask("question")


def test_pipeline_extracts_text_from_content_blocks():
    response = _pipeline_with_fakes(_BlockContentLLM()).ask("What is the capital of France?")

    assert response.answer == "Paris"
