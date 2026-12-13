"""Common provider interface and lightweight registry for translation judges.

Future integrations (generative LLM APIs, Jev, Laya, or council ensembles)
implement JudgeProvider.judge() as a strictly stateless single-item call.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

from .contracts import GenerationSettings, ProviderPayload, RawProviderResult
from .errors import PermanentProviderError


class JudgeProvider(ABC):
    """Stateless provider interface for single-item translation evaluation."""

    provider_name: str
    model_name: str
    is_mock: bool = False

    @abstractmethod
    def judge(self, payload: ProviderPayload, settings: GenerationSettings) -> RawProviderResult:
        """Evaluate a single allowlisted item payload in a fresh stateless context."""


ProviderFactory = Callable[..., JudgeProvider]
_REGISTRY: dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Register a provider factory by lowercase name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("provider name must be non-empty")
    _REGISTRY[key] = factory


def list_providers() -> list[str]:
    """Return sorted registered provider names."""
    return sorted(_REGISTRY)


def create_provider(name: str, **kwargs: Any) -> JudgeProvider:
    """Instantiate a registered provider by name."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise PermanentProviderError(
            f"unknown provider {name!r}; available providers: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key](**kwargs)
