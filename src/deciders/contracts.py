"""Typed data contracts, strict validation, and response parsing for P4 judges."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from .errors import InputValidationError, ResponseValidationError

VALID_CHOICES: tuple[str, ...] = ("A", "B", "tie", "review")
VALID_ROUNDS: tuple[int, ...] = (1, 2, 3)

ALLOWED_INPUT_KEYS_BLIND: frozenset[str] = frozenset(
    {"id", "round", "source", "A", "B", "instruction"}
)
ALLOWED_INPUT_KEYS_REFERENCE: frozenset[str] = frozenset(
    {"id", "round", "source", "A", "B", "instruction", "reference"}
)

# Explicit denylist for clearer error diagnostics in addition to strict allowlisting.
FORBIDDEN_LEAKAGE_KEYS: frozenset[str] = frozenset(
    {
        "direct",
        "pivot",
        "pivot_en",
        "direct_adapter",
        "route",
        "route_a",
        "route_b",
        "output_kind",
        "private_key",
        "route_key",
        "human_choice",
        "human_reason",
        "previous_choice",
        "prior_choice",
        "round1_choice",
        "round2_choice",
        "judge_answer",
    }
)

_DIRECTION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL)


def validate_direction(direction: str) -> str:
    """Validate a filesystem-safe, language-agnostic direction identifier."""
    if not isinstance(direction, str) or not _DIRECTION_RE.match(direction):
        raise InputValidationError(
            f"invalid direction {direction!r}: use alphanumeric/underscore/hyphen (e.g. azj_tur, tur_azj)"
        )
    return direction


def _require_non_empty_str(mapping: Mapping[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InputValidationError(f"{context}: field {key!r} must be a non-empty string")
    return value


def _require_valid_round(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in VALID_ROUNDS:
        raise InputValidationError(f"{context}: 'round' must be an integer in {VALID_ROUNDS}, got {value!r}")
    return value


@dataclass(frozen=True)
class JudgeRequest:
    """Validated judge packet for a single item and round."""

    id: str
    round: int
    source: str
    A: str
    B: str
    instruction: str
    direction: str
    reference: str | None = None

    def canonical_content(self) -> dict[str, Any]:
        """Return the canonical request content included in cache keys."""
        data: dict[str, Any] = {
            "id": self.id,
            "round": self.round,
            "source": self.source,
            "A": self.A,
            "B": self.B,
            "instruction": self.instruction,
        }
        if self.round == 3:
            data["reference"] = self.reference
        return data


@dataclass(frozen=True)
class GenerationSettings:
    """Provider-independent generation parameters included in cache keys."""

    temperature: float = 0.0
    max_tokens: int = 256
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_canonical_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "temperature": float(self.temperature),
            "max_tokens": int(self.max_tokens),
            "seed": self.seed,
        }
        if self.extra:
            data["extra"] = dict(self.extra)
        return data


@dataclass(frozen=True)
class ProviderPayload:
    """Explicitly allowlisted stateless payload delivered to a JudgeProvider."""

    id: str
    round: int
    direction: str
    prompt_version: str
    system_prompt: str
    user_prompt: str
    request_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "round": self.round,
            "direction": self.direction,
            "prompt_version": self.prompt_version,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "request_hash": self.request_hash,
        }


@dataclass(frozen=True)
class UsageMetadata:
    """Optional per-call token, latency, and cost metadata returned by a provider."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    latency_ms: float | None = None
    provider_request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class ProviderConfig:
    """Minimum production-ready configuration contract for a JudgeProvider."""

    provider: str
    model: str
    api_base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 30.0
    settings: GenerationSettings = field(default_factory=GenerationSettings)
    request_limit: int | None = None
    max_retries: int = 2
    retry_budget: int = 50

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise InputValidationError("ProviderConfig.provider must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise InputValidationError("ProviderConfig.model must be a non-empty string")
        if self.timeout_seconds <= 0:
            raise InputValidationError("ProviderConfig.timeout_seconds must be > 0")
        if self.request_limit is not None and self.request_limit <= 0:
            raise InputValidationError("ProviderConfig.request_limit must be > 0 when provided")
        if self.max_retries < 0 or self.retry_budget < 0:
            raise InputValidationError("ProviderConfig retry limits must be >= 0")
        if self.api_key_env is not None and not re.match(r"^[A-Z][A-Z0-9_]{1,63}$", self.api_key_env):
            raise InputValidationError(
                "ProviderConfig.api_key_env must be an uppercase env var name (never a raw secret)"
            )

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize configuration without ever exposing credentials."""
        return {
            "provider": self.provider,
            "model": self.model,
            "api_base_url": self.api_base_url,
            "api_key_env": self.api_key_env,
            "timeout_seconds": float(self.timeout_seconds),
            "settings": self.settings.to_canonical_dict(),
            "request_limit": self.request_limit,
            "max_retries": self.max_retries,
            "retry_budget": self.retry_budget,
        }


@dataclass(frozen=True)
class RawProviderResult:
    """Raw output returned by a JudgeProvider before strict validation."""

    raw_text: str | None = None
    parsed: Mapping[str, Any] | None = None
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    usage: UsageMetadata | None = None


@dataclass(frozen=True)
class JudgeDecision:
    """Validated decision compatible with evaluate_routes.compare and kappa.py."""

    id: str
    round: int
    choice: str
    reason: str

    def to_compatible_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "round": self.round,
            "choice": self.choice,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ProvenanceRecord:
    """Per-item execution provenance stored separately from answers JSONL."""

    id: str
    round: int
    direction: str
    provider: str
    model: str
    prompt_version: str
    request_hash: str
    cache_hit: bool
    attempts: int
    is_mock: bool
    recorded_at: str
    settings: dict[str, Any]
    provider_metadata: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] | None = None
    retry_errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FailureRecord:
    """Recorded failure for an item that did not yield a valid model judgment."""

    id: str
    round: int
    direction: str
    provider: str
    model: str
    prompt_version: str
    request_hash: str
    error_type: str
    error_message: str
    attempts: int
    transient: bool
    failed_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_request(
    raw: Any,
    *,
    direction: str,
    expected_round: int | None = None,
    row_index: int | None = None,
) -> JudgeRequest:
    """Validate an untrusted input packet row against the strict allowlist."""
    direction = validate_direction(direction)
    prefix = f"row {row_index}" if row_index is not None else "request"
    if not isinstance(raw, Mapping):
        raise InputValidationError(f"{prefix}: expected JSON object, got {type(raw).__name__}")

    item_id = _require_non_empty_str(raw, "id", prefix)
    ctx = f"{prefix} ({item_id})"
    round_id = _require_valid_round(raw.get("round"), ctx)
    if expected_round is not None and round_id != expected_round:
        raise InputValidationError(f"{ctx}: expected round {expected_round}, got {round_id}")

    keys = set(raw.keys())
    leaked = sorted(keys & FORBIDDEN_LEAKAGE_KEYS)
    if leaked:
        raise InputValidationError(f"{ctx}: forbidden leakage keys present: {leaked}")

    if round_id in (1, 2):
        if "reference" in keys:
            raise InputValidationError(f"{ctx}: round {round_id} must never include 'reference'")
        allowed = ALLOWED_INPUT_KEYS_BLIND
    else:
        if "reference" not in keys:
            raise InputValidationError(f"{ctx}: round 3 requires 'reference'")
        allowed = ALLOWED_INPUT_KEYS_REFERENCE

    unexpected = sorted(keys - allowed)
    if unexpected:
        raise InputValidationError(f"{ctx}: unexpected input keys not in allowlist: {unexpected}")

    missing = sorted(allowed - keys)
    if missing:
        raise InputValidationError(f"{ctx}: missing required input keys: {missing}")

    source = _require_non_empty_str(raw, "source", ctx)
    cand_a = _require_non_empty_str(raw, "A", ctx)
    cand_b = _require_non_empty_str(raw, "B", ctx)
    instruction = _require_non_empty_str(raw, "instruction", ctx)
    reference = _require_non_empty_str(raw, "reference", ctx) if round_id == 3 else None

    return JudgeRequest(
        id=item_id,
        round=round_id,
        source=source,
        A=cand_a,
        B=cand_b,
        instruction=instruction,
        direction=direction,
        reference=reference,
    )


def validate_decision_dict(data: Any, *, expected_id: str, expected_round: int) -> JudgeDecision:
    """Validate a parsed decision object strictly against the P4 output contract."""
    ctx = f"{expected_id} (round {expected_round})"
    if not isinstance(data, Mapping):
        raise ResponseValidationError(f"{ctx}: expected JSON object, got {type(data).__name__}")

    allowed_keys = {"id", "round", "choice", "reason"}
    extra_keys = sorted(set(data.keys()) - allowed_keys)
    if extra_keys:
        raise ResponseValidationError(f"{ctx}: unexpected response keys: {extra_keys}")

    if "id" in data and data["id"] != expected_id:
        raise ResponseValidationError(f"{ctx}: response id {data['id']!r} does not match {expected_id!r}")

    if "round" in data:
        rval = data["round"]
        if isinstance(rval, bool) or rval != expected_round:
            raise ResponseValidationError(
                f"{ctx}: response round {rval!r} does not match {expected_round!r}"
            )

    choice = data.get("choice")
    if not isinstance(choice, str) or choice not in VALID_CHOICES:
        raise ResponseValidationError(
            f"{ctx}: invalid choice {choice!r}; expected exact value in {VALID_CHOICES}"
        )

    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ResponseValidationError(f"{ctx}: 'reason' must be a non-empty string")

    return JudgeDecision(
        id=expected_id,
        round=expected_round,
        choice=choice,
        reason=reason.strip(),
    )


def parse_and_validate_response(raw: RawProviderResult, request: JudgeRequest) -> JudgeDecision:
    """Parse a RawProviderResult and validate it strictly; never fabricate 'review'."""
    if not isinstance(raw, RawProviderResult):
        raise ResponseValidationError(
            f"{request.id}: provider must return RawProviderResult, got {type(raw).__name__}"
        )

    if raw.parsed is not None:
        obj: Any = raw.parsed
    elif isinstance(raw.raw_text, str) and raw.raw_text.strip():
        text = raw.raw_text.strip()
        fence = _CODE_FENCE_RE.match(text)
        if fence:
            text = fence.group(1).strip()
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ResponseValidationError(f"{request.id}: response is not valid JSON: {exc}") from exc
    else:
        raise ResponseValidationError(f"{request.id}: empty provider response")

    return validate_decision_dict(obj, expected_id=request.id, expected_round=request.round)
