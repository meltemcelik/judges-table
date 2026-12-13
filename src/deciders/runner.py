"""Resumable, stateless, cached judge execution runner with conflict checks.

Supports sequential execution (default, workers=1) and bounded concurrency
(workers=2..8) sharing a thread-safe RPM/TPM RateLimiter and locked atomic
JSONL writes.

Exactly-once caveat: local caching and atomic writes ensure a validated result
is committed at most once locally, but if a remote API executes a request and
the connection drops before the response arrives, a subsequent retry can cause
at-least-once execution on the remote provider side.
"""

from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import os
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import JudgeProvider
from .cache import ResponseCache, atomic_write_json, compute_request_hash, slugify
from .contracts import (
    FailureRecord,
    GenerationSettings,
    JudgeDecision,
    JudgeRequest,
    ProvenanceRecord,
    parse_and_validate_response,
    validate_decision_dict,
    validate_direction,
    validate_request,
)
from .errors import (
    CircuitBreakerOpenError,
    DeciderError,
    InputValidationError,
    OutputConflictError,
    PermanentProviderError,
    QuotaExhaustedError,
    RateLimitError,
    ResponseValidationError,
    ServiceUnavailableError,
    TransientProviderError,
)
from .prompts import DEFAULT_PROMPT_VERSION, build_provider_payload

MAX_BOUNDED_WORKERS = 8


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _estimate_prompt_tokens(payload_chars: int, max_output_tokens: int) -> int:
    """Conservative token estimate (chars/3.2 + capped output) for client-side TPM pacing."""
    return max(1, int(payload_chars / 3.2) + min(max_output_tokens, 256))


class RateLimiter:
    """Thread-safe RPM + TPM rate limiter shared across rounds and worker threads."""

    def __init__(
        self,
        *,
        requests_per_minute: float | None = None,
        tokens_per_minute: int | None = None,
    ) -> None:
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self._min_interval = (60.0 / requests_per_minute) if requests_per_minute else 0.0
        self._lock = threading.Lock()
        self._last_call: float | None = None
        self._token_window: deque[tuple[float, int]] = deque()

    def acquire(self, estimated_tokens: int = 0) -> None:
        """Reserve one request slot (and optional token budget) before calling the provider."""
        if self._min_interval <= 0.0 and not self.tokens_per_minute:
            return

        while True:
            sleep_for = 0.0
            with self._lock:
                now = time.monotonic()

                # Evict token reservations older than 60s.
                while self._token_window and (now - self._token_window[0][0]) >= 60.0:
                    self._token_window.popleft()

                if self._min_interval > 0.0 and self._last_call is not None:
                    rpm_wait = self._min_interval - (now - self._last_call)
                    if rpm_wait > 0.0:
                        sleep_for = max(sleep_for, rpm_wait)

                if self.tokens_per_minute and estimated_tokens > 0:
                    used = sum(toks for _, toks in self._token_window)
                    if used > 0 and (used + estimated_tokens) > self.tokens_per_minute:
                        oldest_ts = self._token_window[0][0]
                        tpm_wait = max(0.05, 60.0 - (now - oldest_ts))
                        sleep_for = max(sleep_for, tpm_wait)

                if sleep_for <= 0.0:
                    self._last_call = now
                    if self.tokens_per_minute and estimated_tokens > 0:
                        self._token_window.append((now, estimated_tokens))
                    return

            time.sleep(sleep_for)


def default_round_output_dir(
    *,
    direction: str,
    provider: JudgeProvider,
    round_id: int,
    base_root: Path = Path("results/p4"),
) -> Path:
    """Collision-safe output path isolating mock and real artifacts by direction/provider/model/round."""
    direction = validate_direction(direction)
    bucket = "mock_judge" if provider.is_mock else "judge_runs"
    run_slug = f"{slugify(provider.provider_name)}__{slugify(provider.model_name)}"
    return base_root / bucket / direction / run_slug / f"round{round_id}"


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a single-round stateless judge execution."""

    direction: str
    prompt_version: str = DEFAULT_PROMPT_VERSION
    settings: GenerationSettings = field(default_factory=GenerationSettings)
    max_retries: int = 2
    retry_budget: int = 50
    retry_backoff_seconds: float = 0.5
    max_consecutive_503: int = 5
    max_api_requests: int | None = None
    requests_per_minute: float | None = None
    tokens_per_minute: int | None = None
    workers: int = 1
    priority_ids: tuple[str, ...] | None = None
    limit: int | None = None
    retry_on_invalid_response: bool = False
    fail_fast: bool = False

    def __post_init__(self) -> None:
        validate_direction(self.direction)
        if self.max_retries < 0:
            raise InputValidationError("max_retries must be >= 0")
        if self.retry_budget < 0:
            raise InputValidationError("retry_budget must be >= 0")
        if self.retry_backoff_seconds < 0:
            raise InputValidationError("retry_backoff_seconds must be >= 0")
        if self.max_consecutive_503 < 0:
            raise InputValidationError("max_consecutive_503 must be >= 0")
        if self.max_api_requests is not None and self.max_api_requests <= 0:
            raise InputValidationError("max_api_requests must be a positive integer when provided")
        if self.requests_per_minute is not None and self.requests_per_minute <= 0:
            raise InputValidationError("requests_per_minute must be > 0 when provided")
        if self.tokens_per_minute is not None and self.tokens_per_minute <= 0:
            raise InputValidationError("tokens_per_minute must be > 0 when provided")
        if not (1 <= self.workers <= MAX_BOUNDED_WORKERS):
            raise InputValidationError(f"workers must be between 1 and {MAX_BOUNDED_WORKERS}")
        if self.limit is not None and self.limit <= 0:
            raise InputValidationError("limit must be a positive integer when provided")
        if self.priority_ids is not None and len(set(self.priority_ids)) != len(self.priority_ids):
            raise InputValidationError("priority_ids must not contain duplicates")


def load_priority_ids(path: Path) -> tuple[str, ...]:
    """Load unique item IDs from a JSONL file (e.g. data/flores200/calibration_ids.jsonl)."""
    path = Path(path)
    if not path.is_file():
        raise InputValidationError(f"priority IDs file not found: {path}")
    ids: list[str] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            ident = row.get("id")
            if not isinstance(ident, str) or not ident.strip():
                raise InputValidationError(f"{path}:{line_no}: missing string 'id'")
            if ident in seen:
                raise InputValidationError(f"{path}:{line_no}: duplicate priority id {ident!r}")
            seen.add(ident)
            ids.append(ident)
    if not ids:
        raise InputValidationError(f"{path}: priority IDs file is empty")
    return tuple(ids)


def order_with_priority(
    requests: list[JudgeRequest],
    priority_ids: tuple[str, ...] | None,
) -> list[JudgeRequest]:
    """Schedule priority IDs first while preserving 100% of the evaluation population."""
    if not priority_ids:
        return list(requests)
    by_id = {r.id: r for r in requests}
    missing = [i for i in priority_ids if i not in by_id]
    if missing:
        raise InputValidationError(
            f"priority_ids contains {len(missing)} IDs absent from input packet, e.g. {missing[:3]}"
        )
    priority_set = set(priority_ids)
    prioritized = [by_id[i] for i in priority_ids]
    remainder = [r for r in requests if r.id not in priority_set]
    return prioritized + remainder


def load_requests(
    input_path: Path,
    *,
    direction: str,
    expected_round: int | None = None,
) -> tuple[list[JudgeRequest], int]:
    """Load and strictly validate a JSONL judge packet file."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise InputValidationError(f"input packet file not found: {input_path}")

    requests: list[JudgeRequest] = []
    seen_ids: set[str] = set()
    detected_round = expected_round

    with input_path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise InputValidationError(
                    f"{input_path}:{line_no}: invalid JSON: {exc}"
                ) from exc
            req = validate_request(
                raw,
                direction=direction,
                expected_round=detected_round,
                row_index=line_no,
            )
            if req.id in seen_ids:
                raise InputValidationError(f"{input_path}:{line_no}: duplicate item id {req.id!r}")
            seen_ids.add(req.id)
            detected_round = req.round
            requests.append(req)

    if not requests or detected_round is None:
        raise InputValidationError(f"{input_path}: input packet file contains no items")
    return requests, detected_round


def _recover_truncated_tail(path: Path) -> int:
    """Trim only an unterminated trailing line left by an interrupted append."""
    if not path.exists():
        return 0
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        end = raw.rfind(b"\n") + 1
        trimmed = len(raw) - end
        with path.open("r+b") as stream:
            stream.truncate(end)
            stream.flush()
            os.fsync(stream.fileno())
        return trimmed
    return 0


def _read_existing_answers(
    path: Path,
    *,
    valid_ids: set[str],
    expected_round: int,
) -> dict[str, JudgeDecision]:
    """Parse and strictly validate existing answer rows; reject corruption or conflicts."""
    if not path.exists():
        return {}
    answers: dict[str, JudgeDecision] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise OutputConflictError(
                    f"{path}:{line_no}: corrupted JSON in existing answers: {exc}"
                ) from exc
            if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                raise OutputConflictError(f"{path}:{line_no}: missing string 'id' in existing answers")
            item_id = raw["id"]
            if item_id not in valid_ids:
                raise OutputConflictError(
                    f"{path}:{line_no}: unexpected id {item_id!r} not in input packet"
                )
            if item_id in answers:
                raise OutputConflictError(f"{path}:{line_no}: duplicate id {item_id!r} in existing answers")
            try:
                decision = validate_decision_dict(
                    raw,
                    expected_id=item_id,
                    expected_round=expected_round,
                )
            except ResponseValidationError as exc:
                raise OutputConflictError(f"{path}:{line_no}: invalid existing answer: {exc}") from exc
            answers[item_id] = decision
    return answers


def _read_existing_provenance(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise OutputConflictError(
                    f"{path}:{line_no}: corrupted JSON in existing provenance: {exc}"
                ) from exc
            if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                raise OutputConflictError(f"{path}:{line_no}: invalid provenance record")
            item_id = raw["id"]
            if item_id in rows:
                raise OutputConflictError(f"{path}:{line_no}: duplicate id {item_id!r} in provenance")
            rows[item_id] = raw
    return rows


def _append_jsonl_synced(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _check_output_isolation(input_path: Path, out_dir: Path, provider: JudgeProvider) -> None:
    """Prevent overwriting frozen input packets or mixing mock and real artifact trees."""
    resolved_in = input_path.resolve().parent
    resolved_out = out_dir.resolve()
    if resolved_out == resolved_in:
        raise OutputConflictError(
            f"output directory {out_dir} must not equal input packet directory {input_path.parent}"
        )
    parts = resolved_out.parts
    p4_tail: tuple[str, ...] = ()
    for idx in range(len(parts) - 1):
        if parts[idx] == "results" and parts[idx + 1] == "p4":
            p4_tail = parts[idx + 2 :]
            break
    if provider.is_mock:
        if p4_tail and not any("mock" in seg.lower() or "smoke" in seg.lower() for seg in p4_tail):
            raise OutputConflictError(
                f"refusing to write synthetic mock outputs into real results/p4 path: {out_dir}"
            )
    else:
        if any("mock" in seg.lower() or seg.lower() == "smoke" for seg in p4_tail):
            raise OutputConflictError(
                f"refusing to write real judge outputs into mock/smoke path: {out_dir}"
            )


def _verify_or_write_run_metadata(
    meta_path: Path,
    *,
    input_path: Path,
    input_sha256: str,
    round_id: int,
    provider: JudgeProvider,
    config: RunConfig,
) -> None:
    expected = {
        "direction": config.direction,
        "round": round_id,
        "provider": provider.provider_name,
        "model": provider.model_name,
        "is_mock": provider.is_mock,
        "output_kind": "synthetic_mock" if provider.is_mock else "llm_judge",
        "prompt_version": config.prompt_version,
        "settings": config.settings.to_canonical_dict(),
        "input_sha256": input_sha256,
    }
    if meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        for key, value in expected.items():
            if existing.get(key) != value:
                raise OutputConflictError(
                    f"run metadata mismatch in {meta_path} for {key!r}: "
                    f"existing={existing.get(key)!r}, current={value!r}"
                )
    else:
        record = {
            **expected,
            "input_path": str(input_path),
            "created_at": _now_utc(),
        }
        atomic_write_json(meta_path, record)


def run_round(
    *,
    input_path: Path,
    provider: JudgeProvider,
    config: RunConfig,
    cache_dir: Path = Path("cache/judge_cache"),
    out_dir: Path | None = None,
    expected_round: int | None = None,
    rate_limiter: RateLimiter | None = None,
    consecutive_503_state: list[int] | None = None,
) -> dict[str, Any]:
    """Execute one blinded/reference round statelessly with cache, resume, and bounded retries."""
    input_path = Path(input_path)
    requests, round_id = load_requests(
        input_path,
        direction=config.direction,
        expected_round=expected_round,
    )
    input_sha256 = _file_sha256(input_path)

    target_out = (
        Path(out_dir)
        if out_dir is not None
        else default_round_output_dir(
            direction=config.direction,
            provider=provider,
            round_id=round_id,
        )
    )
    _check_output_isolation(input_path, target_out, provider)
    target_out.mkdir(parents=True, exist_ok=True)

    lock_path = target_out / "runner.lock"
    with lock_path.open("a", encoding="utf-8") as lock_stream:
        try:
            fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise OutputConflictError(
                f"another judge runner already holds lock {lock_path}"
            ) from exc

        started_at = _now_utc()
        t0 = time.monotonic()

        _verify_or_write_run_metadata(
            target_out / "run_metadata.json",
            input_path=input_path,
            input_sha256=input_sha256,
            round_id=round_id,
            provider=provider,
            config=config,
        )

        answers_path = target_out / f"round{round_id}_answers.jsonl"
        provenance_path = target_out / f"round{round_id}_provenance.jsonl"
        failures_path = target_out / f"round{round_id}_failures.jsonl"

        recovered_bytes = _recover_truncated_tail(answers_path) + _recover_truncated_tail(provenance_path)

        all_ids = {r.id for r in requests}
        req_by_id = {r.id: r for r in requests}
        existing_answers = _read_existing_answers(
            answers_path,
            valid_ids=all_ids,
            expected_round=round_id,
        )
        existing_prov = _read_existing_provenance(provenance_path)

        cache = ResponseCache(cache_dir)

        for item_id, existing_dec in existing_answers.items():
            req = req_by_id[item_id]
            req_hash = compute_request_hash(
                request=req,
                provider=provider.provider_name,
                model=provider.model_name,
                prompt_version=config.prompt_version,
                settings=config.settings,
            )
            if item_id in existing_prov and existing_prov[item_id].get("request_hash") != req_hash:
                raise OutputConflictError(
                    f"{item_id}: existing provenance hash disagrees with current request/config hash"
                )
            cached = cache.get(
                request=req,
                provider=provider.provider_name,
                model=provider.model_name,
                prompt_version=config.prompt_version,
                request_hash=req_hash,
                is_mock=provider.is_mock,
            )
            if cached is not None and cached[0] != existing_dec:
                raise OutputConflictError(
                    f"{item_id}: existing answer disagrees with validated cache entry"
                )

        ordered = order_with_priority(requests, config.priority_ids)
        selected = ordered[: config.limit] if config.limit is not None else ordered

        limiter = rate_limiter or RateLimiter(
            requests_per_minute=config.requests_per_minute,
            tokens_per_minute=config.tokens_per_minute,
        )

        # Phase 1 (main thread): skip already completed and replay warm cache hits.
        skipped_completed = 0
        cache_hits = 0
        succeeded_this_run = 0
        pending: list[tuple[JudgeRequest, str]] = []

        for req in selected:
            if req.id in existing_answers:
                skipped_completed += 1
                continue

            req_hash = compute_request_hash(
                request=req,
                provider=provider.provider_name,
                model=provider.model_name,
                prompt_version=config.prompt_version,
                settings=config.settings,
            )
            cached = cache.get(
                request=req,
                provider=provider.provider_name,
                model=provider.model_name,
                prompt_version=config.prompt_version,
                request_hash=req_hash,
                is_mock=provider.is_mock,
            )
            if cached is not None:
                decision, prov_meta = cached
                _append_jsonl_synced(answers_path, decision.to_compatible_dict())
                if req.id not in existing_prov:
                    prov = ProvenanceRecord(
                        id=req.id,
                        round=round_id,
                        direction=config.direction,
                        provider=provider.provider_name,
                        model=provider.model_name,
                        prompt_version=config.prompt_version,
                        request_hash=req_hash,
                        cache_hit=True,
                        attempts=0,
                        is_mock=provider.is_mock,
                        recorded_at=_now_utc(),
                        settings=config.settings.to_canonical_dict(),
                        provider_metadata=prov_meta,
                    )
                    _append_jsonl_synced(provenance_path, prov.to_dict())
                    existing_prov[req.id] = prov.to_dict()
                existing_answers[req.id] = decision
                cache_hits += 1
                succeeded_this_run += 1
                continue

            pending.append((req, req_hash))

        # Phase 2: live provider execution (sequential when workers==1, bounded pool when workers>1).
        state_lock = threading.Lock()
        io_lock = threading.Lock()
        stop_event = threading.Event()
        cb_counter = consecutive_503_state if consecutive_503_state is not None else [0]
        shared: dict[str, Any] = {
            "provider_calls": 0,
            "retries_used": 0,
            "succeeded": succeeded_this_run,
            "stopped_reason": "completed",
            "failures": [],
            "http_503_errors": 0,
            "max_consecutive_503_observed": cb_counter[0],
            "usage_totals": {
                "calls_with_usage": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            },
        }

        def _reserve_call(is_retry: bool) -> bool:
            with state_lock:
                if stop_event.is_set():
                    return False
                if config.max_api_requests is not None and shared["provider_calls"] >= config.max_api_requests:
                    shared["stopped_reason"] = "max_api_requests_reached"
                    stop_event.set()
                    return False
                if is_retry and shared["retries_used"] >= config.retry_budget:
                    return False
                shared["provider_calls"] += 1
                if is_retry:
                    shared["retries_used"] += 1
                return True

        def _process_pending(req: JudgeRequest, req_hash: str) -> None:
            if stop_event.is_set():
                return

            payload = build_provider_payload(
                req,
                request_hash=req_hash,
                prompt_version=config.prompt_version,
            )
            est_tokens = _estimate_prompt_tokens(
                len(payload.system_prompt) + len(payload.user_prompt),
                config.settings.max_tokens,
            )

            attempts = 0
            decision: JudgeDecision | None = None
            prov_meta: dict[str, Any] = {}
            usage_dict: dict[str, Any] | None = None
            retry_errors: list[dict[str, Any]] = []
            last_error: Exception | None = None
            last_transient = False

            while True:
                is_retry = attempts > 0
                if not _reserve_call(is_retry=is_retry):
                    break

                limiter.acquire(estimated_tokens=est_tokens)
                attempts += 1
                try:
                    raw_result = provider.judge(payload, config.settings)
                    decision = parse_and_validate_response(raw_result, req)
                    prov_meta = dict(raw_result.provider_metadata)
                    usage_dict = raw_result.usage.to_dict() if raw_result.usage is not None else None
                    with state_lock:
                        cb_counter[0] = 0
                    break
                except QuotaExhaustedError as exc:
                    last_error = exc
                    last_transient = False
                    with state_lock:
                        cb_counter[0] = 0
                        shared["stopped_reason"] = "quota_exhausted"
                    stop_event.set()
                    break
                except TransientProviderError as exc:
                    last_error = exc
                    last_transient = True
                    is_503 = isinstance(exc, ServiceUnavailableError)
                    retry_errors.append(
                        {
                            "attempt": attempts,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:300],
                        }
                    )
                    tripped_cb = False
                    with state_lock:
                        if is_503:
                            shared["http_503_errors"] += 1
                            cb_counter[0] += 1
                            shared["max_consecutive_503_observed"] = max(
                                shared["max_consecutive_503_observed"], cb_counter[0]
                            )
                            if config.max_consecutive_503 > 0 and cb_counter[0] >= config.max_consecutive_503:
                                tripped_cb = True
                                shared["stopped_reason"] = "circuit_breaker_503"
                                stop_event.set()
                        else:
                            cb_counter[0] = 0
                    if tripped_cb:
                        last_error = CircuitBreakerOpenError(
                            f"circuit breaker tripped after {cb_counter[0]} consecutive HTTP 503 errors: {exc}"
                        )
                        last_transient = True
                        break
                    if attempts <= config.max_retries:
                        with state_lock:
                            can_more_retries = shared["retries_used"] < config.retry_budget
                            can_more_calls = (
                                config.max_api_requests is None
                                or shared["provider_calls"] < config.max_api_requests
                            )
                            if not can_more_calls and shared["stopped_reason"] == "completed":
                                shared["stopped_reason"] = "max_api_requests_reached"
                                stop_event.set()
                        if can_more_retries and can_more_calls and not stop_event.is_set():
                            backoff = config.retry_backoff_seconds * (2 ** (attempts - 1))
                            if isinstance(exc, RateLimitError) and exc.retry_after_seconds is not None:
                                backoff = max(backoff, exc.retry_after_seconds)
                            if backoff > 0:
                                time.sleep(backoff)
                            continue
                    break
                except ResponseValidationError as exc:
                    last_error = exc
                    last_transient = False
                    with state_lock:
                        cb_counter[0] = 0
                    retry_errors.append(
                        {
                            "attempt": attempts,
                            "error_type": type(exc).__name__,
                            "error_message": str(exc)[:300],
                        }
                    )
                    if config.retry_on_invalid_response and attempts <= config.max_retries:
                        with state_lock:
                            can_more_retries = shared["retries_used"] < config.retry_budget
                            can_more_calls = (
                                config.max_api_requests is None
                                or shared["provider_calls"] < config.max_api_requests
                            )
                        if can_more_retries and can_more_calls and not stop_event.is_set():
                            if config.retry_backoff_seconds > 0:
                                time.sleep(config.retry_backoff_seconds * (2 ** (attempts - 1)))
                            continue
                    break
                except (PermanentProviderError, DeciderError, Exception) as exc:
                    last_error = exc
                    last_transient = False
                    with state_lock:
                        cb_counter[0] = 0
                    break

            if decision is not None:
                cache.put(
                    request=req,
                    provider=provider.provider_name,
                    model=provider.model_name,
                    prompt_version=config.prompt_version,
                    request_hash=req_hash,
                    settings=config.settings,
                    decision=decision,
                    is_mock=provider.is_mock,
                    provider_metadata=prov_meta,
                )
                prov = ProvenanceRecord(
                    id=req.id,
                    round=round_id,
                    direction=config.direction,
                    provider=provider.provider_name,
                    model=provider.model_name,
                    prompt_version=config.prompt_version,
                    request_hash=req_hash,
                    cache_hit=False,
                    attempts=attempts,
                    is_mock=provider.is_mock,
                    recorded_at=_now_utc(),
                    settings=config.settings.to_canonical_dict(),
                    provider_metadata=prov_meta,
                    usage=usage_dict,
                    retry_errors=retry_errors,
                )
                with io_lock:
                    _append_jsonl_synced(answers_path, decision.to_compatible_dict())
                    _append_jsonl_synced(provenance_path, prov.to_dict())
                    existing_answers[req.id] = decision
                    existing_prov[req.id] = prov.to_dict()
                with state_lock:
                    shared["succeeded"] += 1
                    if usage_dict:
                        ut = shared["usage_totals"]
                        ut["calls_with_usage"] += 1
                        ut["input_tokens"] += int(usage_dict.get("input_tokens") or 0)
                        ut["output_tokens"] += int(usage_dict.get("output_tokens") or 0)
                        ut["total_tokens"] += int(usage_dict.get("total_tokens") or 0)
                        ut["estimated_cost_usd"] = round(
                            ut["estimated_cost_usd"] + float(usage_dict.get("estimated_cost_usd") or 0.0),
                            8,
                        )
            elif last_error is not None:
                failure = FailureRecord(
                    id=req.id,
                    round=round_id,
                    direction=config.direction,
                    provider=provider.provider_name,
                    model=provider.model_name,
                    prompt_version=config.prompt_version,
                    request_hash=req_hash,
                    error_type=type(last_error).__name__,
                    error_message=str(last_error),
                    attempts=attempts,
                    transient=last_transient,
                    failed_at=_now_utc(),
                )
                with state_lock:
                    shared["failures"].append(failure)
                    if config.fail_fast and shared["stopped_reason"] == "completed":
                        shared["stopped_reason"] = "fail_fast"
                        stop_event.set()

        if pending:
            if config.workers == 1:
                for req, req_hash in pending:
                    if stop_event.is_set():
                        break
                    _process_pending(req, req_hash)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=config.workers) as pool:
                    futures = [pool.submit(_process_pending, req, req_hash) for req, req_hash in pending]
                    for fut in concurrent.futures.as_completed(futures):
                        fut.result()

        failures: list[FailureRecord] = shared["failures"]
        if failures:
            _atomic_write_jsonl(failures_path, [f.to_dict() for f in failures])
        elif failures_path.exists():
            failures_path.unlink()

        stopped_reason = shared["stopped_reason"]
        if stopped_reason == "completed" and failures:
            stopped_reason = "completed_with_failures"

        choice_counts = Counter(dec.choice for dec in existing_answers.values())
        summary = {
            "direction": config.direction,
            "round": round_id,
            "provider": provider.provider_name,
            "model": provider.model_name,
            "is_mock": provider.is_mock,
            "output_kind": "synthetic_mock" if provider.is_mock else "llm_judge",
            "prompt_version": config.prompt_version,
            "input_path": str(input_path),
            "input_sha256": input_sha256,
            "out_dir": str(target_out),
            "answers_path": str(answers_path),
            "total_input_items": len(requests),
            "selected_items": len(selected),
            "priority_ids_count": len(config.priority_ids) if config.priority_ids else 0,
            "already_completed": skipped_completed,
            "cache_hits": cache_hits,
            "provider_calls": shared["provider_calls"],
            "max_api_requests": config.max_api_requests,
            "requests_per_minute": config.requests_per_minute,
            "tokens_per_minute": config.tokens_per_minute,
            "workers": config.workers,
            "retries_used": shared["retries_used"],
            "http_503_errors": shared["http_503_errors"],
            "max_consecutive_503": config.max_consecutive_503,
            "max_consecutive_503_observed": shared["max_consecutive_503_observed"],
            "succeeded_this_run": shared["succeeded"],
            "total_completed": len(existing_answers),
            "failed_this_run": len(failures),
            "stopped_reason": stopped_reason,
            "choice_counts": dict(sorted(choice_counts.items())),
            "usage_totals": shared["usage_totals"],
            "recovered_truncated_bytes": recovered_bytes,
            "started_at": started_at,
            "finished_at": _now_utc(),
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }
        atomic_write_json(target_out / "run_summary.json", summary)
        return summary


def run_judge_dir(
    *,
    judge_dir: Path,
    provider: JudgeProvider,
    config: RunConfig,
    cache_dir: Path = Path("cache/judge_cache"),
    out_root: Path | None = None,
    rounds: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """Run all specified rounds in a judge packet directory as independent stateless runs."""
    judge_dir = Path(judge_dir)
    summaries: list[dict[str, Any]] = []
    remaining_api = config.max_api_requests
    remaining_retries = config.retry_budget
    stopped_reason = "completed"
    shared_limiter = RateLimiter(
        requests_per_minute=config.requests_per_minute,
        tokens_per_minute=config.tokens_per_minute,
    )
    shared_cb_counter = [0]

    for round_id in rounds:
        if remaining_api is not None and remaining_api <= 0:
            stopped_reason = "max_api_requests_reached"
            break
        packet_path = judge_dir / f"round{round_id}.jsonl"
        round_out = (Path(out_root) / f"round{round_id}") if out_root is not None else None
        round_cfg = RunConfig(
            direction=config.direction,
            prompt_version=config.prompt_version,
            settings=config.settings,
            max_retries=config.max_retries,
            retry_budget=remaining_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            max_consecutive_503=config.max_consecutive_503,
            max_api_requests=remaining_api,
            requests_per_minute=config.requests_per_minute,
            tokens_per_minute=config.tokens_per_minute,
            workers=config.workers,
            priority_ids=config.priority_ids,
            limit=config.limit,
            retry_on_invalid_response=config.retry_on_invalid_response,
            fail_fast=config.fail_fast,
        )
        summary = run_round(
            input_path=packet_path,
            provider=provider,
            config=round_cfg,
            cache_dir=cache_dir,
            out_dir=round_out,
            expected_round=round_id,
            rate_limiter=shared_limiter,
            consecutive_503_state=shared_cb_counter,
        )
        summaries.append(summary)
        remaining_retries = max(0, remaining_retries - summary["retries_used"])
        if remaining_api is not None:
            remaining_api = max(0, remaining_api - summary["provider_calls"])
        if summary["stopped_reason"] in (
            "quota_exhausted",
            "circuit_breaker_503",
            "max_api_requests_reached",
            "fail_fast",
        ):
            stopped_reason = summary["stopped_reason"]
            break

    if stopped_reason == "completed" and any(s["failed_this_run"] > 0 for s in summaries):
        stopped_reason = "completed_with_failures"

    usage_totals = {
        "calls_with_usage": sum(s["usage_totals"]["calls_with_usage"] for s in summaries),
        "input_tokens": sum(s["usage_totals"]["input_tokens"] for s in summaries),
        "output_tokens": sum(s["usage_totals"]["output_tokens"] for s in summaries),
        "total_tokens": sum(s["usage_totals"]["total_tokens"] for s in summaries),
        "estimated_cost_usd": round(
            sum(s["usage_totals"]["estimated_cost_usd"] for s in summaries), 8
        ),
    }

    aggregate = {
        "direction": config.direction,
        "judge_dir": str(judge_dir),
        "provider": provider.provider_name,
        "model": provider.model_name,
        "is_mock": provider.is_mock,
        "output_kind": "synthetic_mock" if provider.is_mock else "llm_judge",
        "prompt_version": config.prompt_version,
        "stopped_reason": stopped_reason,
        "rounds": summaries,
        "totals": {
            "selected_items": sum(s["selected_items"] for s in summaries),
            "already_completed": sum(s["already_completed"] for s in summaries),
            "cache_hits": sum(s["cache_hits"] for s in summaries),
            "provider_calls": sum(s["provider_calls"] for s in summaries),
            "retries_used": sum(s["retries_used"] for s in summaries),
            "succeeded_this_run": sum(s["succeeded_this_run"] for s in summaries),
            "total_completed": sum(s["total_completed"] for s in summaries),
            "failed_this_run": sum(s["failed_this_run"] for s in summaries),
        },
        "usage_totals": usage_totals,
        "recorded_at": _now_utc(),
    }
    if out_root is not None:
        atomic_write_json(Path(out_root) / "rounds_summary.json", aggregate)
    elif summaries:
        parent = Path(summaries[0]["out_dir"]).parent
        atomic_write_json(parent / "rounds_summary.json", aggregate)
    return aggregate
