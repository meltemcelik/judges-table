"""Deterministic offline mock provider for testing the P4 judge pipeline.

Outputs are explicitly labeled synthetic and must never be reported as real
LLM judgments or human calibration data.
"""

from __future__ import annotations

import hashlib

from .base import JudgeProvider, register_provider
from .contracts import GenerationSettings, ProviderPayload, RawProviderResult, VALID_CHOICES

DEFAULT_MOCK_MODEL = "deterministic-mock-v1"
SYNTHETIC_PREFIX = "SYNTHETIC MOCK JUDGMENT (not a real LLM evaluation)"


class MockJudgeProvider(JudgeProvider):
    """Stateless, deterministic mock judge for offline pipeline verification."""

    provider_name = "mock"
    is_mock = True

    def __init__(self, model: str = DEFAULT_MOCK_MODEL, seed: int = 20261213) -> None:
        self.model_name = model
        self.seed = int(seed)
        self.call_count = 0
        self.seen_payloads: list[dict[str, object]] = []

    def judge(self, payload: ProviderPayload, settings: GenerationSettings) -> RawProviderResult:
        self.call_count += 1
        self.seen_payloads.append(payload.to_dict())

        digest = hashlib.sha256(
            f"{self.seed}:{payload.request_hash}".encode("utf-8")
        ).digest()
        choice = VALID_CHOICES[digest[0] % len(VALID_CHOICES)]
        reason = (
            f"{SYNTHETIC_PREFIX}: deterministic choice={choice} "
            f"[direction={payload.direction}, round={payload.round}, hash={payload.request_hash[:8]}]"
        )
        return RawProviderResult(
            parsed={
                "id": payload.id,
                "round": payload.round,
                "choice": choice,
                "reason": reason,
            },
            provider_metadata={
                "synthetic": True,
                "mock_seed": self.seed,
                "temperature": settings.temperature,
            },
        )


def _build_mock_provider(**kwargs: object) -> JudgeProvider:
    model = str(kwargs.get("model") or DEFAULT_MOCK_MODEL)
    seed_val = kwargs.get("seed")
    seed = 20261213 if seed_val is None else int(seed_val)
    return MockJudgeProvider(model=model, seed=seed)


register_provider("mock", _build_mock_provider)
