"""Google Gemini Developer API provider adapter (stateless, structured JSON).

Supports Gemini and Gemma 4 models hosted on the Gemini Developer API
(`gemini-3.5-flash-lite`, `gemma-4-31b-it`) without silent model substitution.

Credentials are read exclusively from the `GEMINI_API_KEY` environment variable,
sent only in the `x-goog-api-key` HTTP header, and never logged, persisted, or
placed in URL query parameters. SSL verification is always enforced (using
SSL_CERT_FILE when configured or `certifi` when available). No tools, browsing,
grounding, or conversation memory are enabled.
"""

from __future__ import annotations

import json
import os
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from .base import JudgeProvider, register_provider
from .contracts import (
    GenerationSettings,
    ProviderPayload,
    RawProviderResult,
    UsageMetadata,
    VALID_CHOICES,
)
from .errors import (
    PermanentProviderError,
    QuotaExhaustedError,
    RateLimitError,
    ResponseValidationError,
    ServiceUnavailableError,
    TransientProviderError,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMMA_MODEL = "gemma-4-31b-it"
DEFAULT_GEMMA_MOE_MODEL = "gemma-4-26b-a4b-it"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_API_KEY_ENV = "GEMINI_API_KEY"
DEFAULT_THINKING_LEVEL = "minimal"
VALID_THINKING_LEVELS: frozenset[str] = frozenset({"minimal", "low", "medium", "high"})
VALID_PRICING_TIERS: frozenset[str] = frozenset({"paid_standard", "paid_batch", "free"})


@dataclass(frozen=True)
class ModelCapabilityProfile:
    """Verified API parameter support for a specific Gemini Developer API model."""

    model_id: str
    supported_thinking_levels: tuple[str, ...]
    default_thinking_level: str
    supports_system_instruction: bool = True
    supports_response_schema: bool = True
    supports_seed: bool = True
    default_pricing_tier: str = "paid_standard"


MODEL_CAPABILITIES: dict[str, ModelCapabilityProfile] = {
    "gemini-3.5-flash-lite": ModelCapabilityProfile(
        model_id="gemini-3.5-flash-lite",
        supported_thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="minimal",
        default_pricing_tier="paid_standard",
    ),
    "gemma-4-31b-it": ModelCapabilityProfile(
        model_id="gemma-4-31b-it",
        # Official Gemini API for Gemma 4 31B accepts tier-based thinkingLevel
        # in ("minimal", "high"); legacy thinkingBudget and low/medium return 400.
        supported_thinking_levels=("minimal", "high"),
        default_thinking_level="minimal",
        default_pricing_tier="free",
    ),
    "gemma-4-26b-a4b-it": ModelCapabilityProfile(
        model_id="gemma-4-26b-a4b-it",
        # Gemma 4 26B A4B MoE (~4B active params, 256K context): native systemInstruction,
        # responseSchema, and thinkingLevel ("minimal"/"high"); never sends thinkingBudget.
        supported_thinking_levels=("minimal", "high"),
        default_thinking_level="minimal",
        default_pricing_tier="free",
    ),
}

# Official Gemini Developer API per-1M-token rates (USD).
# Output pricing includes thinking tokens.
GEMINI_PRICING_PER_MILLION: dict[str, dict[str, tuple[float, float]]] = {
    "gemini-3.5-flash-lite": {
        "paid_standard": (0.30, 2.50),
        "paid_batch": (0.15, 1.25),
        "free": (0.0, 0.0),
    },
    "gemma-4-31b-it": {
        "free": (0.0, 0.0),
    },
    "gemma-4-26b-a4b-it": {
        "free": (0.0, 0.0),
    },
}

JUDGE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "id": {
            "type": "STRING",
            "description": "Exact item ID from the prompt.",
        },
        "round": {
            "type": "INTEGER",
            "description": "Exact evaluation round number (1, 2, or 3).",
        },
        "choice": {
            "type": "STRING",
            "enum": list(VALID_CHOICES),
            "description": "Blind decision: A, B, tie, or review.",
        },
        "reason": {
            "type": "STRING",
            "description": "Concise evidence-based justification prioritizing meaning preservation.",
        },
    },
    "required": ["id", "round", "choice", "reason"],
    "propertyOrdering": ["id", "round", "choice", "reason"],
}

# Transport signature: (url, headers, body_bytes, timeout_seconds) -> (status, response_headers, body_bytes)
HttpTransport = Callable[[str, dict[str, str], bytes, float], tuple[int, dict[str, str], bytes]]


def get_model_capabilities(model: str) -> ModelCapabilityProfile:
    """Return verified capability profile for known models or a conservative default."""
    if model in MODEL_CAPABILITIES:
        return MODEL_CAPABILITIES[model]
    return ModelCapabilityProfile(
        model_id=model,
        supported_thinking_levels=tuple(sorted(VALID_THINKING_LEVELS)),
        default_thinking_level=DEFAULT_THINKING_LEVEL,
    )


def build_ssl_context() -> ssl.SSLContext:
    """Create a strictly verified SSLContext using SSL_CERT_FILE or certifi when available."""
    env_cafile = os.environ.get("SSL_CERT_FILE", "").strip()
    cafile: str | None = None
    if env_cafile and os.path.isfile(env_cafile):
        cafile = env_cafile
    else:
        try:
            import certifi

            bundle = certifi.where()
            if bundle and os.path.isfile(bundle):
                cafile = bundle
        except ImportError:
            cafile = None

    ctx = ssl.create_default_context(cafile=cafile) if cafile else ssl.create_default_context()
    # Explicitly assert strict certificate verification is enabled.
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def redact_secret(text: str, secret: str | None) -> str:
    """Ensure API keys never appear in error messages or logs."""
    if not text:
        return text
    out = text
    if secret and len(secret) >= 4:
        out = out.replace(secret, "[REDACTED]")
    return out


def estimate_gemini_cost_usd(
    model: str,
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    pricing_tier: str = "paid_standard",
) -> float | None:
    """Compute estimated USD cost from official per-1M-token rates, if known."""
    rates = GEMINI_PRICING_PER_MILLION.get(model, {}).get(pricing_tier)
    if rates is None or input_tokens is None or output_tokens is None:
        return None
    in_rate, out_rate = rates
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)


def _default_http_transport(
    url: str,
    headers: dict[str, str],
    body: bytes,
    timeout: float,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    ctx = build_ssl_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        err_body = exc.read() if exc.fp is not None else b""
        return int(exc.code), resp_headers, err_body


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        val = float(raw.strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def _is_daily_or_hard_quota(error_text: str, error_obj: dict[str, Any] | None) -> bool:
    """Distinguish daily/project quota exhaustion from short-lived RPM/TPM rate limits."""
    low = error_text.lower()
    hard_signals = (
        "perday",
        "per_day",
        "requestsperday",
        "daily",
        "rpd",
        "limit: 0",
        "limit\": 0",
        "free_tier_requests",
        "billing",
        "exceeded your current quota",
    )
    rpm_signals = ("perminute", "per_minute", "rpm", "tpm", "tokensperminute", "requestsperminute")

    if error_obj and isinstance(error_obj.get("details"), list):
        details_text = json.dumps(error_obj["details"]).lower()
        if any(s in details_text for s in ("perday", "requestsperday", "daily")):
            return True
        if any(s in details_text for s in rpm_signals):
            return False

    if any(s in low for s in rpm_signals) and not any(s in low for s in ("perday", "requestsperday", "daily")):
        return False
    return any(s in low for s in hard_signals)


def _extract_error_message(body: bytes) -> tuple[str, dict[str, Any] | None]:
    text = body.decode("utf-8", errors="replace").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:400] or "empty error body", None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        err = parsed["error"]
        msg = str(err.get("message") or text[:400])
        status = err.get("status")
        return (f"{status}: {msg}" if status else msg), err
    return text[:400], None


class GeminiJudgeProvider(JudgeProvider):
    """Stateless Google Gemini Developer API judge supporting Gemini & Gemma 4 models."""

    provider_name = "gemini"
    is_mock = False

    def __init__(
        self,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        api_base_url: str = DEFAULT_GEMINI_API_BASE,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        timeout_seconds: float = 30.0,
        thinking_level: str | None = None,
        pricing_tier: str | None = None,
        transport: HttpTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise PermanentProviderError("Gemini API model identifier must be a non-empty string")
        self.model_name = model.strip()
        self.capabilities = get_model_capabilities(self.model_name)

        resolved_thinking = (
            thinking_level if thinking_level is not None else self.capabilities.default_thinking_level
        )
        if resolved_thinking not in self.capabilities.supported_thinking_levels:
            raise PermanentProviderError(
                f"thinking_level {resolved_thinking!r} is not supported for {self.model_name!r}; "
                f"supported levels: {self.capabilities.supported_thinking_levels}"
            )

        resolved_tier = pricing_tier if pricing_tier is not None else self.capabilities.default_pricing_tier
        if resolved_tier not in VALID_PRICING_TIERS:
            raise PermanentProviderError(
                f"invalid pricing_tier {resolved_tier!r}; expected one of {sorted(VALID_PRICING_TIERS)}"
            )
        if timeout_seconds <= 0:
            raise PermanentProviderError("timeout_seconds must be > 0")

        self.api_base_url = api_base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout_seconds = float(timeout_seconds)
        self.thinking_level = resolved_thinking
        self.pricing_tier = resolved_tier
        self._transport: HttpTransport = transport or _default_http_transport

    def _endpoint_url(self) -> str:
        return f"{self.api_base_url}/models/{self.model_name}:generateContent"

    def build_request_body(
        self,
        payload: ProviderPayload,
        settings: GenerationSettings,
    ) -> dict[str, Any]:
        """Build a stateless, tool-free Gemini API generateContent JSON payload."""
        thinking_level = str(settings.extra.get("thinking_level", self.thinking_level))
        if thinking_level not in self.capabilities.supported_thinking_levels:
            raise PermanentProviderError(
                f"thinking_level {thinking_level!r} is not supported for {self.model_name!r}; "
                f"supported levels: {self.capabilities.supported_thinking_levels}"
            )

        gen_config: dict[str, Any] = {
            "temperature": float(settings.temperature),
            "maxOutputTokens": int(settings.max_tokens),
            "thinkingConfig": {
                "thinkingLevel": thinking_level,
            },
        }
        if self.capabilities.supports_response_schema:
            gen_config["responseMimeType"] = "application/json"
            gen_config["responseSchema"] = JUDGE_RESPONSE_SCHEMA
        if settings.seed is not None and self.capabilities.supports_seed:
            gen_config["seed"] = int(settings.seed)

        # Strictly single-turn, stateless request; no tools, browsing, grounding, or memory.
        if self.capabilities.supports_system_instruction:
            return {
                "systemInstruction": {
                    "parts": [{"text": payload.system_prompt}],
                },
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": payload.user_prompt}],
                    }
                ],
                "generationConfig": gen_config,
            }

        combined = f"{payload.system_prompt}\n\n{payload.user_prompt}"
        return {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": combined}],
                }
            ],
            "generationConfig": gen_config,
        }

    def judge(self, payload: ProviderPayload, settings: GenerationSettings) -> RawProviderResult:
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise PermanentProviderError(
                f"missing required environment variable {self.api_key_env}; "
                "configure it in your shell before executing live Gemini API requests"
            )

        url = self._endpoint_url()
        body_obj = self.build_request_body(payload, settings)
        body_bytes = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "x-goog-api-key": api_key,
        }

        t0 = time.monotonic()
        try:
            status, resp_headers, resp_bytes = self._transport(
                url, headers, body_bytes, self.timeout_seconds
            )
        except ssl.SSLError as exc:
            raise PermanentProviderError(
                redact_secret(
                    f"TLS/SSL verification failed (check certifi or SSL_CERT_FILE; verification is never disabled): {exc}",
                    api_key,
                )
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise TransientProviderError(
                redact_secret(f"Gemini API request timed out after {self.timeout_seconds}s: {exc}", api_key)
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLError):
                raise PermanentProviderError(
                    redact_secret(
                        f"TLS/SSL verification failed (check certifi or SSL_CERT_FILE; verification is never disabled): {exc.reason}",
                        api_key,
                    )
                ) from exc
            reason_str = redact_secret(str(exc.reason), api_key)
            if isinstance(exc.reason, (TimeoutError, socket.timeout)) or "timed out" in reason_str.lower():
                raise TransientProviderError(
                    f"Gemini API request timed out after {self.timeout_seconds}s: {reason_str}"
                ) from exc
            raise TransientProviderError(f"Gemini API network error: {reason_str}") from exc
        except Exception as exc:
            raise TransientProviderError(
                redact_secret(f"Gemini API transport error: {exc}", api_key)
            ) from exc

        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if status in (401, 403):
            msg, _ = _extract_error_message(resp_bytes)
            raise PermanentProviderError(
                redact_secret(f"Gemini API authentication/authorization error (HTTP {status}): {msg}", api_key)
            )
        if status == 429:
            msg, err_obj = _extract_error_message(resp_bytes)
            safe_msg = redact_secret(msg, api_key)
            if _is_daily_or_hard_quota(safe_msg, err_obj):
                raise QuotaExhaustedError(f"Gemini API quota exhausted (HTTP 429): {safe_msg}")
            retry_after = _parse_retry_after(resp_headers)
            raise RateLimitError(
                f"Gemini API rate limited (HTTP 429): {safe_msg}",
                retry_after_seconds=retry_after,
            )
        if status == 503:
            msg, _ = _extract_error_message(resp_bytes)
            raise ServiceUnavailableError(
                redact_secret(f"Gemini API transient server error (HTTP 503): {msg}", api_key)
            )
        if status in (408, 500, 502, 504):
            msg, _ = _extract_error_message(resp_bytes)
            raise TransientProviderError(
                redact_secret(f"Gemini API transient server error (HTTP {status}): {msg}", api_key)
            )
        if status >= 400:
            msg, _ = _extract_error_message(resp_bytes)
            raise PermanentProviderError(
                redact_secret(f"Gemini API request failed (HTTP {status}): {msg}", api_key)
            )

        try:
            data = json.loads(resp_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ResponseValidationError(
                redact_secret(f"Gemini API returned invalid HTTP JSON envelope: {exc}", api_key)
            ) from exc

        if not isinstance(data, dict):
            raise ResponseValidationError("Gemini API HTTP response envelope is not a JSON object")

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            prompt_fb = data.get("promptFeedback")
            raise ResponseValidationError(
                f"Gemini API returned no candidates (promptFeedback={prompt_fb!r})"
            )

        cand0 = candidates[0]
        finish_reason = cand0.get("finishReason")
        content = cand0.get("content") or {}
        parts = content.get("parts") or []
        text_chunks = [
            p["text"]
            for p in parts
            if isinstance(p, dict) and isinstance(p.get("text"), str) and not p.get("thought")
        ]
        raw_text = "".join(text_chunks).strip()
        if not raw_text:
            raise ResponseValidationError(
                f"Gemini API returned empty candidate text (finishReason={finish_reason!r})"
            )

        um = data.get("usageMetadata") or {}
        prompt_tokens = um.get("promptTokenCount")
        cand_tokens = um.get("candidatesTokenCount")
        thought_tokens = um.get("thoughtsTokenCount") or 0
        total_tokens = um.get("totalTokenCount")
        billable_output_tokens = (
            int(cand_tokens) + int(thought_tokens)
            if cand_tokens is not None
            else (int(thought_tokens) if thought_tokens else None)
        )
        est_cost = estimate_gemini_cost_usd(
            self.model_name,
            input_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            output_tokens=billable_output_tokens,
            pricing_tier=self.pricing_tier,
        )
        req_id = data.get("responseId") or resp_headers.get("x-goog-request-id")

        usage = UsageMetadata(
            input_tokens=int(prompt_tokens) if prompt_tokens is not None else None,
            output_tokens=billable_output_tokens,
            total_tokens=int(total_tokens) if total_tokens is not None else None,
            estimated_cost_usd=est_cost,
            latency_ms=latency_ms,
            provider_request_id=str(req_id) if req_id else None,
        )

        provider_metadata = {
            "model_version": data.get("modelVersion", self.model_name),
            "finish_reason": finish_reason,
            "thinking_level": str(settings.extra.get("thinking_level", self.thinking_level)),
            "pricing_tier": self.pricing_tier,
            "candidates_token_count": cand_tokens,
            "thoughts_token_count": thought_tokens,
            "latency_ms": latency_ms,
            "response_id": str(req_id) if req_id else None,
        }

        return RawProviderResult(
            raw_text=raw_text,
            provider_metadata=provider_metadata,
            usage=usage,
        )


def _build_gemini_provider(**kwargs: Any) -> JudgeProvider:
    model = str(kwargs.get("model") or DEFAULT_GEMINI_MODEL)
    return GeminiJudgeProvider(
        model=model,
        api_base_url=str(kwargs.get("api_base_url") or DEFAULT_GEMINI_API_BASE),
        api_key_env=str(kwargs.get("api_key_env") or DEFAULT_API_KEY_ENV),
        timeout_seconds=float(kwargs.get("timeout_seconds") or 30.0),
        thinking_level=kwargs.get("thinking_level"),
        pricing_tier=kwargs.get("pricing_tier"),
    )


def _build_gemma_provider(**kwargs: Any) -> JudgeProvider:
    """Convenience alias reusing GeminiJudgeProvider with Gemma 4 31B defaults."""
    model = str(kwargs.get("model") or DEFAULT_GEMMA_MODEL)
    return GeminiJudgeProvider(
        model=model,
        api_base_url=str(kwargs.get("api_base_url") or DEFAULT_GEMINI_API_BASE),
        api_key_env=str(kwargs.get("api_key_env") or DEFAULT_API_KEY_ENV),
        timeout_seconds=float(kwargs.get("timeout_seconds") or 60.0),
        thinking_level=kwargs.get("thinking_level"),
        pricing_tier=kwargs.get("pricing_tier") or "free",
    )


register_provider("gemini", _build_gemini_provider)
register_provider("gemma", _build_gemma_provider)
