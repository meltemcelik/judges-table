"""CLI entry point for stateless P4 translation judge execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import gemini as _gemini  # noqa: F401 - register Google Gemini Developer API provider
from . import mock as _mock  # noqa: F401 - register built-in deterministic mock provider
from .base import create_provider, list_providers
from .contracts import GenerationSettings
from .prompts import DEFAULT_PROMPT_VERSION
from .runner import RunConfig, load_priority_ids, run_judge_dir, run_round


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.deciders",
        description="Stateless, cached, resumable translation judge runner.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        type=Path,
        help="Single round JSONL packet file (e.g. .../judge/round1.jsonl)",
    )
    source_group.add_argument(
        "--judge-dir",
        type=Path,
        help="Directory containing round1.jsonl, round2.jsonl, round3.jsonl",
    )
    parser.add_argument(
        "--direction",
        required=True,
        help="Direction identifier (e.g. azj_tur, tur_azj)",
    )
    parser.add_argument(
        "--provider",
        default="mock",
        choices=list_providers(),
        help="Registered judge provider (default: mock)",
    )
    parser.add_argument("--model", help="Optional model name override for the provider")
    parser.add_argument("--api-base-url", help="Optional API endpoint URL for remote providers")
    parser.add_argument("--timeout-seconds", type=float, default=None, help="Optional per-request timeout in seconds")
    parser.add_argument(
        "--thinking-level",
        choices=("minimal", "low", "medium", "high"),
        default=None,
        help="Optional thinking level for Gemini 3.5+ models (default: minimal)",
    )
    parser.add_argument(
        "--pricing-tier",
        choices=("paid_standard", "paid_batch", "free"),
        default=None,
        help="Optional pricing tier for cost estimation (default: paid_standard)",
    )
    parser.add_argument(
        "--round",
        type=int,
        choices=(1, 2, 3),
        help="Optional round check when using --input",
    )
    parser.add_argument(
        "--rounds",
        nargs="+",
        type=int,
        choices=(1, 2, 3),
        default=[1, 2, 3],
        help="Rounds to execute when using --judge-dir (default: 1 2 3)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory (defaults to collision-safe path under results/p4/mock_judge or judge_runs)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("cache/judge_cache"),
        help="Content-addressed response cache directory (default: cache/judge_cache)",
    )
    parser.add_argument(
        "--prompt-version",
        default=DEFAULT_PROMPT_VERSION,
        help=f"Prompt template version (default: {DEFAULT_PROMPT_VERSION})",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Process at most N items per round")
    parser.add_argument("--priority-ids", type=Path, default=None, help="JSONL file of IDs to schedule first while preserving full population")
    parser.add_argument("--max-api-requests", type=int, default=None, help="Hard cap on actual live API calls (including retries)")
    parser.add_argument("--requests-per-minute", type=float, default=None, help="Optional client-side request rate limit (RPM)")
    parser.add_argument("--tokens-per-minute", type=int, default=None, help="Optional client-side token rate limit (TPM)")
    parser.add_argument("--workers", type=int, default=1, help="Bounded concurrent workers sharing the rate limiter (1-8, default: 1)")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-budget", type=int, default=50)
    parser.add_argument("--backoff-seconds", type=float, default=0.5)
    parser.add_argument(
        "--max-consecutive-503",
        type=int,
        default=5,
        help="Stop cleanly after N consecutive HTTP 503 errors (0 disables, default: 5)",
    )
    parser.add_argument("--retry-on-invalid-response", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    provider_kwargs: dict[str, object] = {}
    if args.model is not None:
        provider_kwargs["model"] = args.model
    if args.api_base_url is not None:
        provider_kwargs["api_base_url"] = args.api_base_url
    if args.timeout_seconds is not None:
        provider_kwargs["timeout_seconds"] = args.timeout_seconds
    if args.thinking_level is not None:
        provider_kwargs["thinking_level"] = args.thinking_level
    if args.pricing_tier is not None:
        provider_kwargs["pricing_tier"] = args.pricing_tier
    if args.seed is not None:
        provider_kwargs["seed"] = args.seed
    provider = create_provider(args.provider, **provider_kwargs)

    extra_settings: dict[str, object] = {}
    if args.thinking_level is not None:
        extra_settings["thinking_level"] = args.thinking_level
    elif args.provider in ("gemini", "gemma"):
        extra_settings["thinking_level"] = "minimal"

    priority_ids = load_priority_ids(args.priority_ids) if args.priority_ids is not None else None

    settings = GenerationSettings(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        extra=extra_settings,
    )
    config = RunConfig(
        direction=args.direction,
        prompt_version=args.prompt_version,
        settings=settings,
        max_retries=args.max_retries,
        retry_budget=args.retry_budget,
        retry_backoff_seconds=args.backoff_seconds,
        max_consecutive_503=args.max_consecutive_503,
        max_api_requests=args.max_api_requests,
        requests_per_minute=args.requests_per_minute,
        tokens_per_minute=args.tokens_per_minute,
        workers=args.workers,
        priority_ids=priority_ids,
        limit=args.limit,
        retry_on_invalid_response=args.retry_on_invalid_response,
        fail_fast=args.fail_fast,
    )

    if args.input is not None:
        result = run_round(
            input_path=args.input,
            provider=provider,
            config=config,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            expected_round=args.round,
        )
        failed = result["failed_this_run"]
    else:
        result = run_judge_dir(
            judge_dir=args.judge_dir,
            provider=provider,
            config=config,
            cache_dir=args.cache_dir,
            out_root=args.out_dir,
            rounds=tuple(args.rounds),
        )
        failed = result["totals"]["failed_this_run"]

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failed > 0 or result.get("stopped_reason") in ("quota_exhausted", "circuit_breaker_503"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
