"""Typed exceptions for the stateless translation judge infrastructure."""


class DeciderError(Exception):
    """Base error for judge infrastructure failures."""


class InputValidationError(DeciderError):
    """Raised when a judge input packet violates schema or anti-leakage rules."""


class ResponseValidationError(DeciderError):
    """Raised when a provider response violates the strict output contract."""


class TransientProviderError(DeciderError):
    """Raised for retryable provider failures (timeouts, rate limits, 5xx)."""


class RateLimitError(TransientProviderError):
    """Raised on transient per-minute/per-token rate limiting (HTTP 429)."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class ServiceUnavailableError(TransientProviderError):
    """Raised on HTTP 503 UNAVAILABLE responses (tracked by the circuit breaker)."""


class CircuitBreakerOpenError(DeciderError):
    """Raised when consecutive HTTP 503 failures trip the bounded circuit breaker."""


class QuotaExhaustedError(DeciderError):
    """Raised when a daily or project quota is exhausted; stops execution cleanly."""


class PermanentProviderError(DeciderError):
    """Raised for non-retryable provider failures (auth, invalid model, 4xx)."""


class CacheValidationError(DeciderError):
    """Raised when a cached entry is corrupted or fails integrity validation."""


class OutputConflictError(DeciderError):
    """Raised when existing output files are corrupted or conflict with run config/cache."""
