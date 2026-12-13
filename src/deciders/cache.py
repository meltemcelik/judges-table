"""Canonical request hashing and validated content-addressed response cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import GenerationSettings, JudgeDecision, JudgeRequest, validate_decision_dict
from .errors import CacheValidationError

CACHE_SCHEMA_VERSION = "p4-cache-v1"
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def slugify(value: str) -> str:
    """Convert an arbitrary identifier into a safe path segment."""
    cleaned = _SLUG_RE.sub("_", value.strip()).strip("._")
    return cleaned or "default"


def canonical_json(data: Any) -> str:
    """Deterministic compact JSON encoding for canonical hashing."""
    return json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def compute_request_hash(
    *,
    request: JudgeRequest,
    provider: str,
    model: str,
    prompt_version: str,
    settings: GenerationSettings,
) -> str:
    """Compute SHA-256 over direction, round, request content, provider, model, prompt, settings."""
    payload = {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "direction": request.direction,
        "round": request.round,
        "request": request.canonical_content(),
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "settings": settings.to_canonical_dict(),
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically using write + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class ResponseCache:
    """Content-addressed, validated, atomic JSON cache for judge decisions."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def entry_path(
        self,
        *,
        provider: str,
        model: str,
        direction: str,
        round_id: int,
        request_hash: str,
    ) -> Path:
        return (
            self.root
            / slugify(provider)
            / slugify(model)
            / slugify(direction)
            / f"round{round_id}"
            / request_hash[:2]
            / f"{request_hash}.json"
        )

    def get(
        self,
        *,
        request: JudgeRequest,
        provider: str,
        model: str,
        prompt_version: str,
        request_hash: str,
        is_mock: bool,
    ) -> tuple[JudgeDecision, dict[str, Any]] | None:
        """Read and strictly validate a cached response, or return None on cache miss."""
        path = self.entry_path(
            provider=provider,
            model=model,
            direction=request.direction,
            round_id=request.round,
            request_hash=request_hash,
        )
        if not path.exists():
            return None

        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CacheValidationError(f"corrupted cache file {path}: {exc}") from exc

        if not isinstance(entry, dict):
            raise CacheValidationError(f"cache file {path} must contain a JSON object")

        expected_meta = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "request_hash": request_hash,
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "direction": request.direction,
            "round": request.round,
            "is_mock": is_mock,
        }
        for key, expected in expected_meta.items():
            if entry.get(key) != expected:
                raise CacheValidationError(
                    f"cache metadata mismatch in {path} for {key!r}: "
                    f"expected {expected!r}, got {entry.get(key)!r}"
                )

        try:
            decision = validate_decision_dict(
                entry.get("decision"),
                expected_id=request.id,
                expected_round=request.round,
            )
        except Exception as exc:
            raise CacheValidationError(f"invalid cached decision in {path}: {exc}") from exc

        metadata = entry.get("provider_metadata", {})
        if not isinstance(metadata, dict):
            raise CacheValidationError(f"invalid provider_metadata in {path}")
        return decision, metadata

    def put(
        self,
        *,
        request: JudgeRequest,
        provider: str,
        model: str,
        prompt_version: str,
        request_hash: str,
        settings: GenerationSettings,
        decision: JudgeDecision,
        is_mock: bool,
        provider_metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Atomically store a validated judge decision in the cache."""
        validated = validate_decision_dict(
            decision.to_compatible_dict(),
            expected_id=request.id,
            expected_round=request.round,
        )
        path = self.entry_path(
            provider=provider,
            model=model,
            direction=request.direction,
            round_id=request.round,
            request_hash=request_hash,
        )
        record = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "request_hash": request_hash,
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "direction": request.direction,
            "round": request.round,
            "is_mock": is_mock,
            "settings": settings.to_canonical_dict(),
            "cached_at": datetime.now(timezone.utc).isoformat(),
            "decision": validated.to_compatible_dict(),
            "provider_metadata": dict(provider_metadata or {}),
        }
        atomic_write_json(path, record)
        return path
