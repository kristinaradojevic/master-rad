"""Model registry — the single place to add or remove models being compared.

Each entry maps a stable key (used by the frontend and stored with results)
to a factory. A model is only offered if its provider's API key is set,
so you can run with any subset of providers configured.
"""

import os
from functools import lru_cache
from pathlib import Path

from .base import LLMProvider
from .openai_provider import OpenAIProvider
from .anthropic_provider import AnthropicProvider
from .local_mlx_provider import LocalMLXProvider

_REGISTRY: dict[str, dict] = {
    "gpt-6.2-astra": {
        "provider": "openai",
        "label": "GPT-6.2 Astra",
        "factory": lambda: OpenAIProvider("gpt-6.2-astra"),
        "env_key": "OPENAI_API_KEY",
    },
    "claude-opus-5-5": {
        "provider": "anthropic",
        "label": "Claude Opus 5.5",
        "factory": lambda: AnthropicProvider("claude-opus-5-5"),
        "env_key": "ANTHROPIC_API_KEY",
    },
}

# The fine-tuned model runs locally via MLX (OpenAI's fine-tuning API was
# shut down for self-serve use in 2026 — see README's Fine-tuning section
# and ml/finetune/train_lora.py). It's served by `mlx_lm.server`, which
# speaks the OpenAI chat-completions protocol, but uses LocalMLXProvider
# rather than plain OpenAIProvider — see that module's docstring for why a
# single call isn't enough for this particular model. Only registered once
# LOCAL_MLX_BASE_URL is set, i.e. once the server is actually meant to be
# running.
#
# The base model and the LoRA adapter are named in every request. Relying on
# the server's --adapter-path doesn't work: mlx_lm.server drops it for app
# requests and serves the untrained base model without any error (seen here).
_local_mlx_base_url = os.getenv("LOCAL_MLX_BASE_URL")
_local_mlx_model = os.getenv("LOCAL_MLX_MODEL") or "mlx-community/gemma-3-12b-it-qat-4bit"
_finetune_dir = Path(__file__).resolve().parents[4] / "ml" / "data" / "finetune"
# Reasoning: the checkpoint at iteration 1000 (lowest validation loss).
# Introduction: the final one (iteration 1200).
_local_mlx_adapter = os.getenv("LOCAL_MLX_ADAPTER") or str(_finetune_dir / "adapters_1000")
_local_mlx_intro_adapter = os.getenv("LOCAL_MLX_INTRO_ADAPTER") or str(_finetune_dir / "adapters")
if _local_mlx_base_url:
    _REGISTRY["local-finetuned-gemma"] = {
        "provider": "local-mlx",
        "label": "Gemma 3 12B (fine-tuned, local)",
        "factory": lambda: LocalMLXProvider(
            _local_mlx_model, base_url=_local_mlx_base_url, adapter_path=_local_mlx_adapter,
            intro_adapter_path=_local_mlx_intro_adapter,
        ),
        "env_key": "LOCAL_MLX_BASE_URL",
    }


def available_models() -> list[dict]:
    return [
        {"key": key, "provider": entry["provider"], "label": entry["label"]}
        for key, entry in _REGISTRY.items()
        if os.getenv(entry["env_key"])
    ]


@lru_cache(maxsize=None)
def get_provider(key: str) -> LLMProvider:
    if key not in _REGISTRY:
        raise KeyError(f"Unknown model: {key}")
    return _REGISTRY[key]["factory"]()
