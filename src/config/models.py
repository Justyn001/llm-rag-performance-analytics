"""
Model configuration — defines all LLM models used in experiments.

This file is the single source of truth for:
- Which models we test (local and cloud)
- Their parameters (temperature, max_tokens, etc.)
- How to identify them in benchmarks

Current selection: two same-model pairs (2 local + 2 cloud = 4 models)
- GPT-OSS 20B: gpt-oss:20b (Ollama) and openai/gpt-oss-20b (Groq free tier)
- Gemma 4 26B A4B: gemma4:26b-a4b-it-qat (Ollama) and gemma-4-26b-a4b-it
  (Google AI Studio free tier)

Reasoning controls are aligned within each pair:
- GPT-OSS 20B uses low reasoning effort locally and in the cloud (hidden output).
- Gemma 4 26B A4B runs with thinking disabled locally and in the cloud.

The registry contains only free local/cloud options; no paid API tiers.
"""

from enum import StrEnum


class ModelProvider(StrEnum):
    """Where the model runs."""

    OLLAMA = "ollama"  # Local models via Ollama
    GROQ = "groq"  # Groq API (free, ultra-fast inference)
    GOOGLE = "google"  # Google Gemini API
    MISTRAL = "mistral"  # Mistral AI API (legacy, not used by current models)


class ModelConfig:
    """Configuration for a single LLM model."""

    def __init__(
        self,
        name: str,
        provider: ModelProvider,
        model_id: str,
        description: str,
        is_local: bool,
        parameters: int | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        quantization: str | None = None,
        reasoning: bool | str | None = None,
    ):
        self.name = name
        self.provider = provider
        self.model_id = model_id
        self.description = description
        self.is_local = is_local
        self.parameters = parameters
        self.temperature = temperature
        self.max_tokens = max_tokens
        # Local models are usually GGUF builds with a known Ollama quantisation
        # tag.  Cloud providers do not expose the deployed weights, so their
        # value is recorded as "provider-managed" in run metadata.
        self.quantization = quantization
        # Provider-neutral reasoning control: False disables thinking, True
        # enables it, and a string selects a named effort/level (e.g. "low").
        # llm_provider maps this to Ollama `think`, Groq `reasoning_effort`,
        # or Google `thinking_level`.
        self.reasoning = reasoning

    def __repr__(self) -> str:
        location = "local" if self.is_local else "cloud"
        return f"ModelConfig({self.name}, {location}, {self.provider.value})"


# =============================================================================
# LOCAL MODELS via Ollama
# =============================================================================

GPT_OSS_20B = ModelConfig(
    name="GPT-OSS 20B",
    provider=ModelProvider.OLLAMA,
    model_id="gpt-oss:20b",
    description="OpenAI GPT-OSS 20B — local MXFP4 model paired with Groq",
    is_local=True,
    parameters=20_900_000_000,
    quantization="MXFP4",
    reasoning="low",
)

GEMMA_4_26B_A4B = ModelConfig(
    name="Gemma 4 26B A4B",
    provider=ModelProvider.OLLAMA,
    model_id="gemma4:26b-a4b-it-qat",
    description="Google Gemma 4 26B A4B MoE — local QAT Q4_0 paired with Google AI Studio",
    is_local=True,
    parameters=25_200_000_000,
    quantization="Q4_0",
    reasoning=False,
)

# =============================================================================
# CLOUD MODELS (via API — free tier)
# =============================================================================

GROQ_GPT_OSS_20B = ModelConfig(
    name="Groq GPT-OSS 20B",
    provider=ModelProvider.GROQ,
    model_id="openai/gpt-oss-20b",
    description="OpenAI GPT-OSS 20B on Groq — free tier, paired with local gpt-oss:20b",
    is_local=False,
    parameters=20_900_000_000,
    quantization="provider-managed",
    reasoning="low",
)

GOOGLE_GEMMA_4_26B_A4B = ModelConfig(
    name="Google Gemma 4 26B A4B",
    provider=ModelProvider.GOOGLE,
    model_id="gemma-4-26b-a4b-it",
    description="Google Gemma 4 26B A4B on Google AI Studio — free, paired with local QAT",
    is_local=False,
    parameters=25_200_000_000,
    quantization="provider-managed",
    reasoning=False,
)

# =============================================================================
# ALL MODELS — use this in experiments
# =============================================================================

LOCAL_MODELS = [
    GPT_OSS_20B,
    GEMMA_4_26B_A4B,
]

CLOUD_MODELS = [
    GROQ_GPT_OSS_20B,
    GOOGLE_GEMMA_4_26B_A4B,
]

ALL_MODELS = LOCAL_MODELS + CLOUD_MODELS
