# src/deciders — Stateless Translation Judge Infrastructure

Provider-independent, stateless, cached, and resumable evaluation infrastructure for Project 4 blinded A/B translation judging. Supports both translation directions (`azj_tur`, `tur_azj`, or any custom direction identifier) and is designed for future generative LLM APIs, Jev, Laya, and multi-provider judge councils.

## Architecture & Module Responsibilities

| Module | Responsibility |
| --- | --- |
| `base.py` | Abstract `JudgeProvider` interface (`judge(payload, settings)`) and provider registry (`register_provider`, `create_provider`, `list_providers`). |
| `contracts.py` | Frozen dataclasses (`JudgeRequest`, `GenerationSettings`, `ProviderPayload`, `RawProviderResult`, `JudgeDecision`, `ProvenanceRecord`, `FailureRecord`), strict allowlist input validation, and strict JSON response parsing. |
| `prompts.py` | Versioned prompt builder (`p4-judge-v1`) prioritizing meaning preservation over fluency, defining `A`/`B`/`tie`/`review`, enforcing Round 1–2 blindness vs Round 3 reference inclusion, and escaping untrusted data blocks. |
| `cache.py` | Canonical SHA-256 request hashing and validated, atomic content-addressed JSON cache (`ResponseCache`). |
| `runner.py` | Single-round (`run_round`) and multi-round (`run_judge_dir`) resumable execution with lockfiles (`runner.lock`), truncated-tail recovery, conflict detection, bounded transient retries, and execution summaries. |
| `mock.py` | Deterministic offline `MockJudgeProvider` (`is_mock=True`) emitting explicitly labeled synthetic decisions for pipeline verification. |
| `gemini.py` | Production Google Gemini Developer API adapter (`GeminiJudgeProvider`, default model `gemini-3.5-flash-lite`) using stateless REST `generateContent`, strict JSON `responseSchema`, `thinkingLevel="minimal"`, `x-goog-api-key` header auth, secret redaction, and usage/cost tracking. |
| `cli.py` / `__main__.py` | `python -m src.deciders` CLI entry point. |
| `errors.py` | Typed error hierarchy separating input validation, response validation, transient vs permanent provider failures, cache corruption, and output conflicts. |

## Environment Setup

Historical NLLB and COMET environments are preserved in `src/eval/requirements.txt` and `src/eval/requirements-routes.txt`. For lightweight local judge development and running the full test suite without modifying global Python packages or upgrading `torch`:

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r src/deciders/requirements.txt
.venv/bin/python -m pytest tests -v
```

## CLI Usage

Run all three rounds on the development pilot with the deterministic offline mock provider:

```sh
.venv/bin/python -m src.deciders \
  --judge-dir results/p4/overnight_2026-12-13/pilot/judge \
  --direction azj_tur_pilot \
  --provider mock
```

Run a single round file with explicit limits and retry budgets:

```sh
.venv/bin/python -m src.deciders \
  --input results/p4/overnight_2026-12-13/pilot/judge/round1.jsonl \
  --direction azj_tur_pilot \
  --provider mock \
  --limit 3 \
  --max-retries 2 \
  --retry-budget 50
```

## Input & Output Contracts

### Inputs (existing frozen P4 judge packages)

- Forward full: `results/p4/overnight_2026-12-13/full/judge/round{1,2,3}.jsonl`
- Reverse full: `results/p4/reverse_tur_azj/judge/round{1,2,3}.jsonl`
- Dev pilot: `results/p4/overnight_2026-12-13/pilot/judge/round{1,2,3}.jsonl`

Strict allowlist:
- Rounds 1 & 2: `id`, `round`, `source`, `A`, `B`, `instruction` (`reference` is forbidden).
- Round 3: `id`, `round`, `source`, `A`, `B`, `instruction`, `reference` (`reference` is required).

### Outputs

Output directories are collision-safe by default:
- Mock runs: `results/p4/mock_judge/<direction>/<provider>__<model>/round<N>/`
- Real runs: `results/p4/judge_runs/<direction>/<provider>__<model>/round<N>/`

Files per round:
- `round<N>_answers.jsonl`: minimal format compatible with `src/eval/evaluate_routes.py compare` and `data/calibration/kappa.py`:
  ```json
  {"id": "flores200-dev-0001", "round": 1, "choice": "A", "reason": "..."}
  ```
  Valid `choice` values are strictly `"A"`, `"B"`, `"tie"`, or `"review"`.
- `round<N>_provenance.jsonl`: per-item `request_hash`, `cache_hit`, `attempts`, `provider`, `model`, `prompt_version`, `is_mock`, `settings`, `recorded_at`, `provider_metadata`.
- `round<N>_failures.jsonl`: recorded only when items fail after retries; failed items are never written to `round<N>_answers.jsonl` and never coerced to `"review"`.
- `run_metadata.json` and `run_summary.json`: immutable run provenance and execution counters.

## Prompt Design (`p4-judge-v1`)

The system prompt evaluates (1) semantic adequacy, (2) factual preservation, (3) negation, (4) quantities and numbers, (5) entity and participant roles, (6) omissions and additions, and (7) grammatical correctness and fluency, explicitly prioritizing meaning preservation over fluency.

All dataset fields (`instruction`, `source`, `A`, `B`, and Round 3 `reference`) are serialized as JSON strings inside delimited XML tags and declared strictly as untrusted evaluation data so text inside translations cannot hijack instructions or output schemas. Every item and round is executed in a fresh, stateless call.

## Cache, Resume & Reliability

- **Canonical cache key:** SHA-256 over `cache_schema_version`, `direction`, `round`, canonical request content, `provider`, `model`, `prompt_version`, and canonical `settings`.
- **Cache layout:** `cache/judge_cache/<provider>/<model>/<direction>/round<N>/<hash[:2]>/<hash>.json` (gitignored).
- **Atomic & validated I/O:** Cache entries are written via temp file + `fsync` + `os.replace`. Reads verify metadata, hash, and strict decision schema; corrupted entries raise `CacheValidationError`.
- **Resume & recovery:** Interrupted writes leaving an unterminated trailing line in `answers.jsonl` or `provenance.jsonl` are safely truncated to the last newline. Corrupted complete lines, duplicate IDs, unexpected IDs, metadata mismatches, or cache disagreements raise `OutputConflictError`.
- **Retries:** Only `TransientProviderError` is retried by default, bounded by both per-item `--max-retries` and run-wide `--retry-budget`. `PermanentProviderError` and `ResponseValidationError` fail cleanly without fabricating `"review"`.
- **Exactly-once limitation:** Local caching and atomic writes guarantee at-most-once local commit per validated response, but cannot guarantee remote exactly-once execution if a remote API processes/bills a request and the network drops before the response is received.

## Security Boundaries

- Providers receive only the allowlisted `ProviderPayload` (`id`, `round`, `direction`, `prompt_version`, `system_prompt`, `user_prompt`, `request_hash`).
- Forbidden leakage keys (`direct`, `pivot`, `pivot_en`, `direct_adapter`, `route`, `private_key`, `human_choice`, prior round answers, etc.) are rejected at input load time.
- Mock providers cannot write into real `results/p4/` paths (only paths containing `mock` or `smoke`), and real providers cannot write into `mock_judge/` or `smoke/`.
- Never commit `.env` credentials or `**/PRIVATE_route_key.jsonl`; both remain gitignored.

## Production Provider Integration Points

To add a production provider (e.g., OpenAI, Anthropic, Gemini, Jev, or Laya):
1. Configure via `ProviderConfig` (`provider`, exact `model`, optional `api_base_url`, `api_key_env` variable name only, `timeout_seconds`, `settings`, `request_limit`, `max_retries`, `retry_budget`).
2. Create an adapter module under `src/deciders/` (e.g. `openai_provider.py`, `jev.py`, `laya.py`) implementing `JudgeProvider` with `is_mock = False`, returning `RawProviderResult` (with optional `UsageMetadata` for token/latency/cost rollup into `run_summary.json`).
3. Read credentials only from environment variables inside the adapter (never persist keys in cache, logs, or `provider_metadata`).
4. Map rate limits / timeouts / 5xx to `TransientProviderError` and auth / 4xx / bad-config errors to `PermanentProviderError`.
5. Register the adapter via `register_provider("<name>", factory)` and import it in `src/deciders/cli.py`.
6. For a council of judges, run multiple registered providers independently against the same packets; each writes to its own `<provider>__<model>/` directory and cache namespace.

## Post-Judgment Analysis & Calibration

- Three-round normalization, order consistency, position-bias indicators, reference-induced changes, and blind `conflict_review.xlsx` export: [`src/eval/analyze_judge_rounds.py`](../eval/analyze_judge_rounds.py) (see [`src/eval/ROUTES.md`](../eval/ROUTES.md)).
- Isolated post-judgment A/B → Direct/Pivot route decoding (analyst-only): [`src/eval/decode_routes.py`](../eval/decode_routes.py).
- Both blind bilingual calibration workbooks are generated from the frozen 100 `calibration_ids.jsonl` via `data/calibration/build_review_sheet.py`:
  - Forward (`azj_tur`): `data/calibration/calibration_review_azj_tur.xlsx`
  - Reverse (`tur_azj`): `data/calibration/calibration_review_tur_azj.xlsx`
  - Direction-specific Cohen's κ reporting (`results/p4/calibration/<direction>/`): [`data/calibration/kappa.py`](../../data/calibration/kappa.py) (see [`data/calibration/README.md`](../../data/calibration/README.md)).

## Google Gemini Developer API (`gemini-3.5-flash-lite`)

### Credential Setup

Export your key in the shell only (never commit `.env` or pass secrets on the CLI):

```sh
export GEMINI_API_KEY="<your-google-ai-studio-key>"
```

The adapter sends the key exclusively via the `x-goog-api-key` HTTP header (never in URL query parameters), redacts it from all exceptions, and never enables tools, browsing, Google Search grounding, or conversation memory.

### Official Pricing & Quotas (verified via `ai.google.dev`)

- **`gemini-3.5-flash-lite`:**
  - **Free Tier (`--pricing-tier free`):** `$0` within per-project limits — **15 RPM**, **500 RPD**, **250,000 input TPM** (resets midnight PT; per-project, not per key; Batch API unavailable).
  - **Paid Standard (`--pricing-tier paid_standard`):** `$0.30` / 1M input tokens, `$2.50` / 1M output tokens (includes thinking tokens).
  - **Paid Batch API (`--pricing-tier paid_batch`, Paid Tier only):** 50% discount (`$0.15` / 1M input, `$1.25` / 1M output).
- **`gemma-4-31b-it` / `gemma-4-26b-a4b-it` (`--provider gemma --model <id>`):**
  - **Free Tier (`--pricing-tier free`):** `$0`, 256K context window. `gemma-4-26b-a4b-it` is a Mixture-of-Experts (MoE) model (~26B total / ~4B active parameters), offering faster latency and lower overload sensitivity than dense `gemma-4-31b-it`.
  - **TPM & 503 reliability:** Hosted Free Tier Gemma models commonly enforce a **~15,000–16,000 TPM** ceiling and can experience HTTP 503 `UNAVAILABLE` high-demand spikes. Use `--tokens-per-minute 14000` (or higher if confirmed on your AI Studio Rate Limits panel) and the built-in `--max-consecutive-503 5` circuit breaker, which stops cleanly after 5 consecutive HTTP 503 errors without wasting requests so you can resume later.
  - **API Capabilities:** Both `gemma-4-31b-it` and `gemma-4-26b-a4b-it` support native `systemInstruction`, structured JSON `responseMimeType`/`responseSchema`, and `thinkingConfig.thinkingLevel` in **`("minimal", "high")`** (legacy `thinkingBudget` and `"low"`/`"medium"` are rejected locally).
  - **TLS/SSL:** Uses `SSL_CERT_FILE` if set, otherwise automatically loads `certifi.where()` with `ssl.CERT_REQUIRED` and `check_hostname=True` (never disables SSL verification).

### Gemma 4 26B A4B Controlled Development Pilot Commands (18 Judgments — Dev Data Only, Awaiting Authorization)

- **Forward (`azj_tur_pilot`, 3 FLORES `dev` NLLB items × 3 rounds = 9 decisions, max 15 calls incl. retries):**
  ```sh
  .venv/bin/python -m src.deciders \
    --judge-dir results/p4/overnight_2026-12-13/pilot/judge \
    --direction azj_tur_pilot \
    --provider gemma \
    --model gemma-4-26b-a4b-it \
    --temperature 0.0 \
    --max-tokens 256 \
    --thinking-level minimal \
    --timeout-seconds 60 \
    --requests-per-minute 12 \
    --tokens-per-minute 14000 \
    --workers 1 \
    --max-retries 2 \
    --retry-budget 6 \
    --max-consecutive-503 5 \
    --max-api-requests 15 \
    --pricing-tier free \
    --out-dir results/p4/judge_pilot/azj_tur/gemini__gemma-4-26b-a4b-it \
    --cache-dir cache/judge_cache
  ```
- **Reverse (`tur_azj_pilot`, 3 FLORES `dev` trap sanity items × 3 rounds = 9 decisions, max 15 calls incl. retries):**
  ```sh
  .venv/bin/python -m src.deciders \
    --judge-dir results/p4/dev_pilots/tur_azj_dev_traps/judge \
    --direction tur_azj_pilot \
    --provider gemma \
    --model gemma-4-26b-a4b-it \
    --temperature 0.0 \
    --max-tokens 256 \
    --thinking-level minimal \
    --timeout-seconds 60 \
    --requests-per-minute 12 \
    --tokens-per-minute 14000 \
    --workers 1 \
    --max-retries 2 \
    --retry-budget 6 \
    --max-consecutive-503 5 \
    --max-api-requests 15 \
    --pricing-tier free \
    --out-dir results/p4/judge_pilot/tur_azj/gemini__gemma-4-26b-a4b-it \
    --cache-dir cache/judge_cache
  ```

### Calibration-Subset Fallback Plan (100 Frozen IDs per Direction = 600 Judgments Total)

If the full 6,072-judgment run cannot finish before the presentation due to server load, run the exact 100 frozen calibration IDs (`data/flores200/calibration_ids.jsonl`) across all 3 rounds per direction (300 judgments/direction, 600 total) and analyze them with `--subset-ids` so subset results (`100 / 1,012`, `split_scope: "calibration_subset_fallback"`) are explicitly distinguished from full-population results (`1,012 / 1,012`):

```sh
# 1. Judge 100 frozen calibration IDs x 3 rounds (replace azj_tur/full with tur_azj/reverse_tur_azj for reverse)
.venv/bin/python -m src.deciders \
  --judge-dir results/p4/overnight_2026-12-13/full/judge \
  --direction azj_tur \
  --provider gemma \
  --model gemma-4-26b-a4b-it \
  --priority-ids data/flores200/calibration_ids.jsonl \
  --limit 100 \
  --temperature 0.0 \
  --max-tokens 256 \
  --thinking-level minimal \
  --timeout-seconds 60 \
  --requests-per-minute 14 \
  --tokens-per-minute 14000 \
  --workers 2 \
  --max-retries 2 \
  --retry-budget 50 \
  --max-consecutive-503 5 \
  --max-api-requests 350 \
  --pricing-tier free \
  --out-dir results/p4/judge_runs/azj_tur/gemini__gemma-4-26b-a4b-it \
  --cache-dir cache/judge_cache

# 2. Analyze explicitly as calibration_subset_fallback (never conflate with full 1,012 population)
.venv/bin/python -m src.eval.analyze_judge_rounds analyze \
  --direction azj_tur \
  --answers-root results/p4/judge_runs/azj_tur/gemini__gemma-4-26b-a4b-it \
  --subset-ids data/flores200/calibration_ids.jsonl \
  --out-dir results/p4/judge_analysis/azj_tur/gemini__gemma-4-26b-a4b-it_calibration_subset
```

*(Resuming later WITHOUT `--limit 100` seamlessly continues from item 101 to 1,012 reusing all 300 completed calibration judgments from disk/cache.)*

### Full Held-Out Experiment Commands (`gemma-4-31b-it`, 6,072 Judgments Total — Calibration IDs Prioritized, Do Not Mix Models)

Pass `--priority-ids data/flores200/calibration_ids.jsonl` to evaluate the 100 frozen calibration items first while preserving all 1,012 items per round (3,036 calls per direction; 6,072 total):

- **Forward (`azj_tur`, 1,012 × 3 = 3,036 decisions):**
  ```sh
  .venv/bin/python -m src.deciders \
    --judge-dir results/p4/overnight_2026-12-13/full/judge \
    --direction azj_tur \
    --provider gemma \
    --model gemma-4-31b-it \
    --priority-ids data/flores200/calibration_ids.jsonl \
    --temperature 0.0 \
    --max-tokens 256 \
    --thinking-level minimal \
    --timeout-seconds 60 \
    --requests-per-minute 24 \
    --tokens-per-minute 14000 \
    --workers 2 \
    --max-retries 2 \
    --retry-budget 150 \
    --max-api-requests 3300 \
    --pricing-tier free \
    --out-dir results/p4/judge_runs/azj_tur/gemini__gemma-4-31b-it \
    --cache-dir cache/judge_cache
  ```
- **Reverse (`tur_azj`, 1,012 × 3 = 3,036 decisions):**
  ```sh
  .venv/bin/python -m src.deciders \
    --judge-dir results/p4/reverse_tur_azj/judge \
    --direction tur_azj \
    --provider gemma \
    --model gemma-4-31b-it \
    --priority-ids data/flores200/calibration_ids.jsonl \
    --temperature 0.0 \
    --max-tokens 256 \
    --thinking-level minimal \
    --timeout-seconds 60 \
    --requests-per-minute 24 \
    --tokens-per-minute 14000 \
    --workers 2 \
    --max-retries 2 \
    --retry-budget 150 \
    --max-api-requests 3300 \
    --pricing-tier free \
    --out-dir results/p4/judge_runs/tur_azj/gemini__gemma-4-31b-it \
    --cache-dir cache/judge_cache
  ```

*(Adjust `--tokens-per-minute` upward to match your AI Studio dashboard TPM quota if it exceeds 15K TPM; never mix `gemini-3.5-flash-lite` and `gemma-4-31b-it` outputs within the same experiment.)*

## Current Limitations

- Live `gemma-4-31b-it` pilot and full held-out runs await user authorization and dashboard TPM confirmation.
- Completed `gemini-3.5-flash-lite` pilot outputs (`results/p4/judge_pilot/azj_tur/gemini__gemini-3.5-flash-lite/`) are preserved separately as diagnostic `dev` pilot artifacts and must not be mixed with `gemma-4-31b-it` experiments.
- Real held-out LLM judge outputs and Cohen's κ calibration reports remain pending until full held-out judging completes.

*(Original module note: Member 3 decision-model adapters `laya.py`, `jev.py`, `anyjev.py`, `openai.py` integrate through `JudgeProvider` in `base.py`.)*
