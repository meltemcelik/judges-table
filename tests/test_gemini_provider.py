"""Offline mocked tests for the Google Gemini Developer API judge adapter."""

from __future__ import annotations

import json
import socket
import urllib.error
from pathlib import Path

import pytest

from src.deciders import (
    DEFAULT_GEMINI_MODEL,
    GeminiJudgeProvider,
    GenerationSettings,
    PermanentProviderError,
    QuotaExhaustedError,
    RateLimitError,
    ResponseValidationError,
    RunConfig,
    TransientProviderError,
    VALID_CHOICES,
    build_provider_payload,
    compute_request_hash,
    create_provider,
    estimate_gemini_cost_usd,
    list_providers,
    run_judge_dir,
    run_round,
    validate_request,
)


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _packet(item_id: str, round_id: int = 1, reference: str | None = None) -> dict:
    row = {
        "id": item_id,
        "round": round_id,
        "source": f"Mənbə cümlə {item_id}.",
        "A": f"Aday A {item_id}.",
        "B": f"Aday B {item_id}.",
        "instruction": "Compare meaning preservation and Turkish fluency. Return A, B, tie, or review (low confidence), with a short reason.",
    }
    if reference is not None:
        row["reference"] = reference
    return row


def _gemini_ok_body(
    item_id: str,
    round_id: int,
    choice: str,
    reason: str = "A preserves the quantity accurately.",
    *,
    prompt_tokens: int = 900,
    cand_tokens: int = 60,
    thought_tokens: int = 20,
    response_id: str = "resp-abc-123",
    raw_text_override: str | None = None,
) -> bytes:
    text = raw_text_override if raw_text_override is not None else json.dumps(
        {"id": item_id, "round": round_id, "choice": choice, "reason": reason},
        ensure_ascii=False,
    )
    envelope = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": cand_tokens,
            "thoughtsTokenCount": thought_tokens,
            "totalTokenCount": prompt_tokens + cand_tokens + thought_tokens,
        },
        "modelVersion": DEFAULT_GEMINI_MODEL,
        "responseId": response_id,
    }
    return json.dumps(envelope).encode("utf-8")


def test_gemini_registered_request_payload_isolation_and_all_four_choices(tmp_path, monkeypatch):
    assert "gemini" in list_providers()
    default_provider = create_provider("gemini")
    assert default_provider.model_name == "gemini-3.5-flash-lite"
    assert default_provider.is_mock is False

    fake_secret = "AIzaSy-TEST-FAKE-SECRET-VALUE-9999"
    monkeypatch.setenv("GEMINI_API_KEY", fake_secret)

    captured_requests: list[tuple[str, dict[str, str], dict]] = []
    choices_by_id = {f"id-{i}": VALID_CHOICES[i] for i in range(4)}

    def fake_transport(url, headers, body_bytes, timeout):
        body = json.loads(body_bytes.decode("utf-8"))
        captured_requests.append((url, headers, body))
        # Verify key is in header only, never in URL query string.
        assert "?key=" not in url and fake_secret not in url
        assert url.endswith("/v1beta/models/gemini-3.5-flash-lite:generateContent")
        assert headers["x-goog-api-key"] == fake_secret
        # Verify strictly stateless single-turn payload with structured JSON and NO tools/grounding/memory.
        assert "tools" not in body and "toolConfig" not in body and "cachedContent" not in body
        assert len(body["contents"]) == 1 and body["contents"][0]["role"] == "user"
        gc = body["generationConfig"]
        assert gc["responseMimeType"] == "application/json"
        assert gc["responseSchema"]["properties"]["choice"]["enum"] == ["A", "B", "tie", "review"]
        assert gc["thinkingConfig"] == {"thinkingLevel": "minimal"}
        assert gc["temperature"] == 0.0 and gc["maxOutputTokens"] == 256
        assert timeout == 30.0

        user_text = body["contents"][0]["parts"][0]["text"]
        assert "<reference_translation>" not in user_text
        item_id = next(k for k in choices_by_id if f"Item ID: {k}" in user_text)
        return 200, {"x-goog-request-id": f"hdr-{item_id}"}, _gemini_ok_body(
            item_id, 1, choices_by_id[item_id], response_id=f"resp-{item_id}"
        )

    pkt = _write_jsonl(tmp_path / "round1.jsonl", [_packet(f"id-{i}", 1) for i in range(4)])
    provider = GeminiJudgeProvider(transport=fake_transport, pricing_tier="paid_standard")
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cfg = RunConfig(
        direction="azj_tur",
        settings=GenerationSettings(temperature=0.0, max_tokens=256, extra={"thinking_level": "minimal"}),
        retry_backoff_seconds=0.0,
    )

    s1 = run_round(input_path=pkt, provider=provider, config=cfg, cache_dir=cache_dir, out_dir=out_dir)
    assert s1["provider_calls"] == 4 and s1["succeeded_this_run"] == 4 and s1["failed_this_run"] == 0
    assert s1["choice_counts"] == {"A": 1, "B": 1, "review": 1, "tie": 1}
    assert s1["stopped_reason"] == "completed"
    # Usage rollup: 4 * 900 in = 3600, 4 * (60 + 20) out = 320, total = 3920.
    assert s1["usage_totals"]["input_tokens"] == 3600
    assert s1["usage_totals"]["output_tokens"] == 320
    assert s1["usage_totals"]["total_tokens"] == 3920
    expected_cost = round(4 * ((900 * 0.30 + 80 * 2.50) / 1_000_000.0), 8)
    assert s1["usage_totals"]["estimated_cost_usd"] == pytest.approx(expected_cost)
    assert estimate_gemini_cost_usd("gemini-3.5-flash-lite", input_tokens=1_000_000, output_tokens=1_000_000, pricing_tier="paid_batch") == pytest.approx(1.40)
    assert estimate_gemini_cost_usd("gemini-3.5-flash-lite", input_tokens=1_000_000, output_tokens=1_000_000, pricing_tier="free") == 0.0

    # Verify cache hit works with ZERO HTTP calls even after removing GEMINI_API_KEY from env!
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s2 = run_round(input_path=pkt, provider=provider, config=cfg, cache_dir=cache_dir, out_dir=tmp_path / "out_replay")
    assert s2["provider_calls"] == 0 and s2["cache_hits"] == 4 and s2["total_completed"] == 4
    assert len(captured_requests) == 4

    # Verify secret never persisted in any output or cache file.
    for fp in list(out_dir.rglob("*")) + list(cache_dir.rglob("*")):
        if fp.is_file():
            assert fake_secret not in fp.read_text(encoding="utf-8", errors="ignore")


def test_gemini_invalid_json_and_incomplete_responses_rejected(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-TEST-KEY-1111")
    req = validate_request(_packet("id-0", 1), direction="azj_tur")
    payload = build_provider_payload(
        req,
        request_hash=compute_request_hash(
            request=req, provider="gemini", model=DEFAULT_GEMINI_MODEL, prompt_version="p4-judge-v1", settings=GenerationSettings()
        ),
    )

    # 1. Incomplete truncated JSON inside candidate text -> ResponseValidationError in parse step.
    p_trunc = GeminiJudgeProvider(
        transport=lambda *a: (200, {}, _gemini_ok_body("id-0", 1, "A", raw_text_override='{"id":"id-0","round":1,"choice":"A"'))
    )
    raw = p_trunc.judge(payload, GenerationSettings())
    from src.deciders import parse_and_validate_response

    with pytest.raises(ResponseValidationError):
        parse_and_validate_response(raw, req)

    # 2. Empty candidates list -> ResponseValidationError immediately.
    p_empty = GeminiJudgeProvider(
        transport=lambda *a: (200, {}, json.dumps({"candidates": [], "promptFeedback": {"blockReason": "OTHER"}}).encode())
    )
    with pytest.raises(ResponseValidationError, match="no candidates"):
        p_empty.judge(payload, GenerationSettings())

    # 3. Corrupted HTTP JSON envelope -> ResponseValidationError.
    p_bad_env = GeminiJudgeProvider(transport=lambda *a: (200, {}, b"<html>502</html>"))
    with pytest.raises(ResponseValidationError, match="invalid HTTP JSON"):
        p_bad_env.judge(payload, GenerationSettings())


def test_gemini_auth_redaction_timeout_5xx_and_rate_limit_errors(monkeypatch):
    req = validate_request(_packet("id-0", 1), direction="azj_tur")
    payload = build_provider_payload(
        req,
        request_hash=compute_request_hash(
            request=req, provider="gemini", model=DEFAULT_GEMINI_MODEL, prompt_version="p4-judge-v1", settings=GenerationSettings()
        ),
    )

    # Missing GEMINI_API_KEY -> PermanentProviderError.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(PermanentProviderError, match="GEMINI_API_KEY"):
        GeminiJudgeProvider(transport=lambda *a: (200, {}, b"{}")).judge(payload, GenerationSettings())

    secret = "AIzaSy-SUPER-SECRET-98765"
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    # HTTP 401/403 echoing secret -> PermanentProviderError with secret redacted.
    err_body = json.dumps({"error": {"status": "UNAUTHENTICATED", "message": f"API key {secret} invalid"}}).encode()
    with pytest.raises(PermanentProviderError) as exc_info:
        GeminiJudgeProvider(transport=lambda *a: (401, {}, err_body)).judge(payload, GenerationSettings())
    assert secret not in str(exc_info.value) and "[REDACTED]" in str(exc_info.value)

    # HTTP 429 per-minute rate limit -> RateLimitError (transient) with Retry-After parsed.
    rpm_body = json.dumps({"error": {"status": "RESOURCE_EXHAUSTED", "message": "RequestsPerMinute limit exceeded"}}).encode()
    with pytest.raises(RateLimitError) as rl_exc:
        GeminiJudgeProvider(transport=lambda *a: (429, {"retry-after": "2.5"}, rpm_body)).judge(payload, GenerationSettings())
    assert rl_exc.value.retry_after_seconds == 2.5

    # HTTP 429 daily quota exhaustion -> QuotaExhaustedError (stops run cleanly).
    rpd_body = json.dumps({"error": {"status": "RESOURCE_EXHAUSTED", "message": "GenerateRequestsPerDayPerProjectPerModel exceeded"}}).encode()
    with pytest.raises(QuotaExhaustedError):
        GeminiJudgeProvider(transport=lambda *a: (429, {}, rpd_body)).judge(payload, GenerationSettings())

    # HTTP 503 -> TransientProviderError.
    with pytest.raises(TransientProviderError, match="HTTP 503"):
        GeminiJudgeProvider(transport=lambda *a: (503, {}, b'{"error":{"message":"overloaded"}}')).judge(payload, GenerationSettings())

    # Socket timeout & URLError timeout -> TransientProviderError with secret redacted.
    def raise_timeout(*a):
        raise socket.timeout(f"timed out sending {secret}")

    with pytest.raises(TransientProviderError) as t_exc:
        GeminiJudgeProvider(transport=raise_timeout).judge(payload, GenerationSettings())
    assert secret not in str(t_exc.value) and "timed out" in str(t_exc.value)

    def raise_url_timeout(*a):
        raise urllib.error.URLError(TimeoutError("read timed out"))

    with pytest.raises(TransientProviderError, match="timed out"):
        GeminiJudgeProvider(transport=raise_url_timeout).judge(payload, GenerationSettings())


def test_quota_exhaustion_and_max_api_requests_budget_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-TEST-BUDGET-KEY")
    jdir = tmp_path / "judge"
    for r_id in (1, 2, 3):
        rows = [_packet(f"flores200-dev-000{i}", r_id, reference=("Ref." if r_id == 3 else None)) for i in (1, 2, 3)]
        _write_jsonl(jdir / f"round{r_id}.jsonl", rows)

    # 1. Request budget enforcement across rounds (max_api_requests=4 out of 9 items), then clean resume.
    calls = 0

    def ok_transport(url, headers, body_bytes, timeout):
        nonlocal calls
        calls += 1
        user_text = json.loads(body_bytes.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        item_id = next(f"flores200-dev-000{i}" for i in (1, 2, 3) if f"Item ID: flores200-dev-000{i}" in user_text)
        r_id = next(r for r in (1, 2, 3) if f"Round: {r}" in user_text)
        return 200, {}, _gemini_ok_body(item_id, r_id, "A")

    provider = GeminiJudgeProvider(transport=ok_transport)
    out_root = tmp_path / "budget_out"
    cache_dir = tmp_path / "budget_cache"
    agg1 = run_judge_dir(
        judge_dir=jdir,
        provider=provider,
        config=RunConfig(direction="azj_tur", max_api_requests=4, retry_backoff_seconds=0.0),
        cache_dir=cache_dir,
        out_root=out_root,
    )
    assert calls == 4
    assert agg1["stopped_reason"] == "max_api_requests_reached"
    assert agg1["totals"]["provider_calls"] == 4
    assert agg1["totals"]["total_completed"] == 4
    assert agg1["totals"]["failed_this_run"] == 0

    # Resume without cap: completes remaining 5 items with zero duplicate calls on first 4.
    agg2 = run_judge_dir(
        judge_dir=jdir,
        provider=provider,
        config=RunConfig(direction="azj_tur", retry_backoff_seconds=0.0),
        cache_dir=cache_dir,
        out_root=out_root,
    )
    assert calls == 9
    assert agg2["stopped_reason"] == "completed"
    assert agg2["totals"]["already_completed"] == 4
    assert agg2["totals"]["provider_calls"] == 5
    assert agg2["totals"]["total_completed"] == 9

    # 2. Quota exhaustion stops immediately across remaining items and remaining rounds.
    q_calls = 0

    def quota_transport(url, headers, body_bytes, timeout):
        nonlocal q_calls
        q_calls += 1
        if q_calls == 1:
            return 200, {}, _gemini_ok_body("flores200-dev-0001", 1, "B")
        body = json.dumps({"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded: limit: 0 PerDay"}}).encode()
        return 429, {}, body

    q_agg = run_judge_dir(
        judge_dir=jdir,
        provider=GeminiJudgeProvider(transport=quota_transport),
        config=RunConfig(direction="azj_tur", max_retries=2, retry_backoff_seconds=0.0),
        cache_dir=tmp_path / "q_cache",
        out_root=tmp_path / "q_out",
    )
    assert q_calls == 2  # 1 ok + 1 quota failure; zero retries, zero calls to item 3 or rounds 2-3!
    assert q_agg["stopped_reason"] == "quota_exhausted"
    assert q_agg["totals"]["total_completed"] == 1
    assert q_agg["totals"]["failed_this_run"] == 1
    assert len(q_agg["rounds"]) == 1


def test_gemini_rate_limit_retry_after_and_rpm_pacing(tmp_path, monkeypatch):
    import src.deciders.runner as runner_mod

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-TEST-PACE-KEY")
    sleeps: list[float] = []
    clock = [1000.0]

    def fake_sleep(s):
        sleeps.append(s)
        clock[0] += s

    monkeypatch.setattr(runner_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runner_mod.time, "sleep", fake_sleep)

    pkt = _write_jsonl(tmp_path / "round1.jsonl", [_packet("p-1", 1), _packet("p-2", 1)])
    attempts = {"p-1": 0, "p-2": 0}

    def transport(url, headers, body_bytes, timeout):
        user_text = json.loads(body_bytes.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        item_id = "p-1" if "Item ID: p-1" in user_text else "p-2"
        attempts[item_id] += 1
        if item_id == "p-1" and attempts[item_id] == 1:
            body = json.dumps({"error": {"status": "RESOURCE_EXHAUSTED", "message": "PerMinute limit"}}).encode()
            return 429, {"retry-after": "3.0"}, body
        return 200, {}, _gemini_ok_body(item_id, 1, "tie")

    summary = run_round(
        input_path=pkt,
        provider=GeminiJudgeProvider(transport=transport),
        config=RunConfig(
            direction="azj_tur",
            max_retries=2,
            retry_budget=5,
            retry_backoff_seconds=0.5,
            requests_per_minute=12.0,  # 5.0s spacing between calls
        ),
        cache_dir=tmp_path / "cache",
        out_dir=tmp_path / "out",
    )
    assert summary["succeeded_this_run"] == 2 and summary["retries_used"] == 1
    assert any(s == 3.0 for s in sleeps)  # Retry-After honored
    assert any(4.0 <= s <= 5.1 for s in sleeps)  # 12 RPM pacing applied
    prov = [json.loads(l) for l in (tmp_path / "out" / "round1_provenance.jsonl").read_text(encoding="utf-8").splitlines()]
    p1_prov = next(r for r in prov if r["id"] == "p-1")
    assert p1_prov["attempts"] == 2 and len(p1_prov["retry_errors"]) == 1
    assert p1_prov["retry_errors"][0]["error_type"] == "RateLimitError"


def test_gemma_4_31b_capabilities_thought_stripping_and_ssl(tmp_path, monkeypatch):
    import ssl
    from src.deciders import (
        DEFAULT_GEMMA_MODEL,
        build_ssl_context,
        get_model_capabilities,
    )

    assert "gemma" in list_providers()
    gemma_via_alias = create_provider("gemma")
    gemma_via_gemini = create_provider("gemini", model="gemma-4-31b-it")
    assert gemma_via_alias.provider_name == "gemini" == gemma_via_gemini.provider_name
    assert gemma_via_alias.model_name == DEFAULT_GEMMA_MODEL == "gemma-4-31b-it"
    assert gemma_via_alias.pricing_tier == "free" == gemma_via_gemini.pricing_tier

    caps = get_model_capabilities("gemma-4-31b-it")
    assert caps.supported_thinking_levels == ("minimal", "high")
    assert caps.supports_system_instruction is True and caps.supports_response_schema is True

    # Unsupported thinking levels ("low", "medium") fail locally before any API call.
    for bad_level in ("low", "medium"):
        with pytest.raises(PermanentProviderError, match="not supported"):
            GeminiJudgeProvider(model="gemma-4-31b-it", thinking_level=bad_level)

    # SSL context always enforces strict certificate verification and uses certifi / SSL_CERT_FILE.
    ctx = build_ssl_context()
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True

    # SSL errors fail permanently without blind retries and redact secrets.
    secret = "AIzaSy-SSL-TEST-SECRET-4444"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    req = validate_request(_packet("g-1", 1), direction="tur_azj")
    payload = build_provider_payload(
        req,
        request_hash=compute_request_hash(
            request=req, provider="gemini", model="gemma-4-31b-it", prompt_version="p4-judge-v1", settings=GenerationSettings()
        ),
    )

    def raise_ssl(*a):
        raise urllib.error.URLError(ssl.SSLCertVerificationError(f"cert failed for {secret}"))

    with pytest.raises(PermanentProviderError) as ssl_exc:
        GeminiJudgeProvider(model="gemma-4-31b-it", transport=raise_ssl).judge(payload, GenerationSettings())
    assert "TLS/SSL verification failed" in str(ssl_exc.value) and secret not in str(ssl_exc.value)

    # Verify Gemma 4 payload format (no thinkingBudget!) and stripping of thought parts.
    seen_body = {}

    def gemma_transport(url, headers, body_bytes, timeout):
        assert url.endswith("/v1beta/models/gemma-4-31b-it:generateContent")
        body = json.loads(body_bytes.decode("utf-8"))
        seen_body.update(body)
        assert "thinkingBudget" not in json.dumps(body)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
        assert "systemInstruction" in body
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        envelope = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"thought": True, "text": "Internal reasoning that must be stripped."},
                            {"text": json.dumps({"id": "g-1", "round": 1, "choice": "B", "reason": "B keeps the number."})},
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 880,
                "candidatesTokenCount": 45,
                "thoughtsTokenCount": 30,
                "totalTokenCount": 955,
            },
            "modelVersion": "gemma-4-31b-it",
            "responseId": "gemma-resp-1",
        }
        return 200, {}, json.dumps(envelope).encode("utf-8")

    p = GeminiJudgeProvider(model="gemma-4-31b-it", transport=gemma_transport)
    raw = p.judge(payload, GenerationSettings(temperature=0.0, max_tokens=256))
    assert raw.usage is not None
    assert raw.usage.input_tokens == 880 and raw.usage.output_tokens == 75 and raw.usage.estimated_cost_usd == 0.0
    from src.deciders import parse_and_validate_response

    dec = parse_and_validate_response(raw, req)
    assert dec.choice == "B" and "Internal reasoning" not in dec.reason


def test_bounded_concurrency_tpm_limiter_and_priority_ids(tmp_path, monkeypatch):
    import src.deciders.runner as runner_mod
    from src.deciders import RateLimiter, load_priority_ids, order_with_priority

    # 1. TPM limiter sleeps when sliding token window would be exceeded.
    tpm_sleeps: list[float] = []
    fake_now = [100.0]

    def fake_sleep(sec):
        tpm_sleeps.append(sec)
        fake_now[0] += sec

    monkeypatch.setattr(runner_mod.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(runner_mod.time, "sleep", fake_sleep)
    rl = RateLimiter(requests_per_minute=30.0, tokens_per_minute=2000)
    rl.acquire(estimated_tokens=1200)
    rl.acquire(estimated_tokens=1200)  # 1200 + 1200 > 2000 -> must wait ~60s!
    assert any(s >= 55.0 for s in tpm_sleeps)

    # 2. Priority IDs schedule calibration IDs first while preserving 100% of population.
    rows = [_packet(f"flores200-devtest-{i:04d}", 1) for i in range(1, 7)]
    pkt = _write_jsonl(tmp_path / "round1.jsonl", rows)
    prio_file = _write_jsonl(
        tmp_path / "prio.jsonl",
        [{"id": "flores200-devtest-0005"}, {"id": "flores200-devtest-0002"}],
    )
    prio_ids = load_priority_ids(prio_file)
    reqs = [validate_request(r, direction="azj_tur") for r in rows]
    ordered = order_with_priority(reqs, prio_ids)
    assert [r.id for r in ordered] == [
        "flores200-devtest-0005",
        "flores200-devtest-0002",
        "flores200-devtest-0001",
        "flores200-devtest-0003",
        "flores200-devtest-0004",
        "flores200-devtest-0006",
    ]

    # 3. Bounded concurrency (workers=3) respects max_api_requests and writes valid non-interleaved JSONL.
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-CONCURRENT-KEY")
    seen_order: list[str] = []

    def concurrent_transport(url, headers, body_bytes, timeout):
        user_text = json.loads(body_bytes.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        item_id = next(f"flores200-devtest-{i:04d}" for i in range(1, 7) if f"Item ID: flores200-devtest-{i:04d}" in user_text)
        seen_order.append(item_id)
        return 200, {}, _gemini_ok_body(item_id, 1, "A")

    out_dir = tmp_path / "conc_out"
    s = run_round(
        input_path=pkt,
        provider=GeminiJudgeProvider(model="gemma-4-31b-it", transport=concurrent_transport),
        config=RunConfig(
            direction="azj_tur",
            workers=3,
            priority_ids=prio_ids,
            max_api_requests=4,
            retry_backoff_seconds=0.0,
        ),
        cache_dir=tmp_path / "conc_cache",
        out_dir=out_dir,
    )
    assert s["provider_calls"] == 4 and s["total_completed"] == 4
    assert s["stopped_reason"] == "max_api_requests_reached" and s["workers"] == 3
    answers = [json.loads(l) for l in (out_dir / "round1_answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(answers) == 4 and len({a["id"] for a in answers}) == 4
    # Priority IDs were dispatched first.
    assert {"flores200-devtest-0005", "flores200-devtest-0002"}.issubset({a["id"] for a in answers})


def test_reverse_dev_pilot_packets_are_valid_blind_dev_only():
    from src.eval.analyze_judge_rounds import load_and_validate_packets

    rev_pilot = Path("results/p4/dev_pilots/tur_azj_dev_traps/judge")
    packets, ordered_ids, r3_align = load_and_validate_packets(rev_pilot, "tur_azj_pilot")
    assert len(ordered_ids) == 3
    assert all(ident.startswith("flores200-dev-") for ident in ordered_ids)
    assert all(v == "same" for v in r3_align.values())
    for r_id in (1, 2):
        assert all("reference" not in row for row in packets[r_id].values())
    assert all("reference" in row for row in packets[3].values())


def test_gemma_4_26b_a4b_compatibility_and_model_isolation(monkeypatch):
    from src.deciders import DEFAULT_GEMMA_MOE_MODEL, get_model_capabilities

    assert DEFAULT_GEMMA_MOE_MODEL == "gemma-4-26b-a4b-it"
    p_moe = create_provider("gemma", model="gemma-4-26b-a4b-it")
    assert p_moe.provider_name == "gemini"
    assert p_moe.model_name == "gemma-4-26b-a4b-it"
    assert p_moe.pricing_tier == "free"
    assert get_model_capabilities("gemma-4-26b-a4b-it").supported_thinking_levels == ("minimal", "high")

    with pytest.raises(PermanentProviderError, match="not supported"):
        GeminiJudgeProvider(model="gemma-4-26b-a4b-it", thinking_level="medium")

    req = validate_request(_packet("moe-1", 1), direction="azj_tur")
    h_31b = compute_request_hash(
        request=req, provider="gemini", model="gemma-4-31b-it", prompt_version="p4-judge-v1", settings=GenerationSettings()
    )
    h_26b = compute_request_hash(
        request=req, provider="gemini", model="gemma-4-26b-a4b-it", prompt_version="p4-judge-v1", settings=GenerationSettings()
    )
    assert h_31b != h_26b

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-MOE-TEST-KEY")

    def moe_transport(url, headers, body_bytes, timeout):
        assert url.endswith("/v1beta/models/gemma-4-26b-a4b-it:generateContent")
        body = json.loads(body_bytes.decode("utf-8"))
        assert "thinkingBudget" not in json.dumps(body)
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
        return 200, {}, _gemini_ok_body("moe-1", 1, "A", prompt_tokens=900, cand_tokens=55, thought_tokens=0)

    raw = GeminiJudgeProvider(model="gemma-4-26b-a4b-it", transport=moe_transport).judge(
        build_provider_payload(req, request_hash=h_26b),
        GenerationSettings(),
    )
    assert raw.usage is not None and raw.usage.estimated_cost_usd == 0.0


def test_http_503_circuit_breaker_trips_resets_and_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSy-CB-TEST-KEY")
    jdir = tmp_path / "judge"
    for r_id in (1, 2, 3):
        rows = [_packet(f"flores200-dev-000{i}", r_id, reference=("Ref." if r_id == 3 else None)) for i in (1, 2, 3)]
        _write_jsonl(jdir / f"round{r_id}.jsonl", rows)

    # 1. Consecutive 503s trip circuit breaker cleanly across items & prevent wasting remaining rounds.
    cb_calls = 0
    err_503 = json.dumps({"error": {"status": "UNAVAILABLE", "message": "high demand"}}).encode()

    def failing_503_transport(url, headers, body_bytes, timeout):
        nonlocal cb_calls
        cb_calls += 1
        if cb_calls == 1:
            return 200, {}, _gemini_ok_body("flores200-dev-0001", 1, "A")
        return 503, {}, err_503

    out_root = tmp_path / "cb_out"
    cache_dir = tmp_path / "cb_cache"
    agg = run_judge_dir(
        judge_dir=jdir,
        provider=GeminiJudgeProvider(model="gemma-4-26b-a4b-it", transport=failing_503_transport),
        config=RunConfig(
            direction="azj_tur_pilot",
            max_retries=2,
            retry_budget=10,
            max_consecutive_503=3,
            retry_backoff_seconds=0.0,
        ),
        cache_dir=cache_dir,
        out_root=out_root,
    )
    # 1 success (resets counter) + 3 consecutive 503s on item 2 -> trips breaker immediately!
    assert cb_calls == 4
    assert agg["stopped_reason"] == "circuit_breaker_503"
    assert agg["totals"]["total_completed"] == 1
    assert agg["totals"]["failed_this_run"] == 1
    assert len(agg["rounds"]) == 1  # rounds 2 and 3 never dispatched!
    fails = [json.loads(l) for l in (out_root / "round1" / "round1_failures.jsonl").read_text().splitlines()]
    assert fails[0]["error_type"] == "CircuitBreakerOpenError"

    # 2. Non-consecutive 503s reset the counter on success and resume cleanly to 9/9.
    res_calls = 0

    def flaky_recovering_transport(url, headers, body_bytes, timeout):
        nonlocal res_calls
        res_calls += 1
        user_text = json.loads(body_bytes.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        item_id = next(f"flores200-dev-000{i}" for i in (1, 2, 3) if f"Item ID: flores200-dev-000{i}" in user_text)
        r_id = next(r for r in (1, 2, 3) if f"Round: {r}" in user_text)
        if res_calls in (1, 4):  # isolated single 503s below threshold of 3
            return 503, {}, err_503
        return 200, {}, _gemini_ok_body(item_id, r_id, "B")

    agg2 = run_judge_dir(
        judge_dir=jdir,
        provider=GeminiJudgeProvider(model="gemma-4-26b-a4b-it", transport=flaky_recovering_transport),
        config=RunConfig(
            direction="azj_tur_pilot",
            max_retries=2,
            retry_budget=10,
            max_consecutive_503=3,
            retry_backoff_seconds=0.0,
        ),
        cache_dir=cache_dir,
        out_root=out_root,
    )
    assert agg2["stopped_reason"] == "completed"
    assert agg2["totals"]["already_completed"] == 1
    assert agg2["totals"]["total_completed"] == 9
    assert agg2["totals"]["failed_this_run"] == 0



