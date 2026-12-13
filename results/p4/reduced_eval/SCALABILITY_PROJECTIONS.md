# Scalability Analysis & Mathematical Projections (`gemma-4-26b-a4b-it`)

> **Epistemic boundary:** Section 1 reports **actual measured telemetry** from the stopped Gemma 4 26B A4B Round 1 run. Sections 2–3 report **mathematical projections and simulated scenarios** — not measured full-dataset judge runs.

## 1. Measured Production Telemetry (Actual Observations)

| Metric | Measured Value |
| --- | ---: |
| Model & Tier | `gemma-4-26b-a4b-it` (Free Tier, \$0.00) |
| Valid Round 1 judgments | 58 |
| Cumulative API attempts | 113 (`1.9483` attempts / valid judgment) |
| HTTP 503 `UNAVAILABLE` errors | 49 (`43.36%` of all attempts) |
| Cumulative wall-clock time | 827.24 s (`13.79` min) |
| Effective throughput (incl. retries & pacing) | `4.207` judgments/min (`14.263` s/judgment) |
| Successful call latency (`n=58`) | min `2.15`s, median `5.59`s, mean `7.73`s, p90 `15.09`s, max `28.77`s |
| Mean tokens/call (measured R1 blind) | `822.1` input, `120.9` output, `943.0` total |
| 3-round weighted token model (incl. R3 ref +10.7% in) | `851.4` input, `120.9` output, `972.3` total |

## 2. Scenario Definitions

- **Optimistic (Simulated):** Off-peak contention — `5%` HTTP 503 rate (`1.053` attempts/judgment), `11.5` judgments/min (`5.22` s/judgment effective under 14K TPM cap with `workers=2`).
- **Observed (Mathematical Projection):** Direct extrapolation of measured production telemetry — `43.36%` HTTP 503 rate (`1.9483` attempts/judgment), `4.207` judgments/min (`14.263` s/judgment).
- **Pessimistic (Simulated):** Sustained peak congestion — `60%` HTTP 503 rate (`2.50` attempts/judgment), p90 latency + circuit-breaker cool-downs (`2.0` judgments/min, `30.0` s/judgment).

## 3. Projected Runtime, API Attempts & Token Volume (3 Rounds per Example)

| Examples (Judgments) | Valid Tokens (In / Out / Total) | Optimistic (Simulated) | Observed (Projected) | Pessimistic (Simulated) | Gemma Free Cost | Counterfactual Paid Ref* |
| --- | --- | --- | --- | --- | ---: | --- |
| **20** (60) | 51,086 / 7,253 / 58,339 | 64 calls, **0.09h** (5.2m) | 117 calls, **0.24h** (14.3m) | 150 calls, **0.5h** (1d RPD) | \$0.00 | Std \$0.03 / Batch \$0.02 |
| **100** (300) | 255,428 / 36,264 / 291,692 | 316 calls, **0.43h** (26.1m) | 585 calls, **1.19h** (71.3m) | 750 calls, **2.5h** (1d RPD) | \$0.00 | Std \$0.17 / Batch \$0.08 |
| **500** (1,500) | 1,277,138 / 181,319 / 1,458,457 | 1,579 calls, **2.17h** (130.4m) | 2,923 calls, **5.94h** (356.5m) | 3,750 calls, **12.5h** (1d RPD) | \$0.00 | Std \$0.84 / Batch \$0.42 |
| **1,012** (3,036) | 2,584,927 / 366,990 / 2,951,917 | 3,196 calls, **4.4h** (264.0m) | 5,916 calls, **12.03h** (721.7m) | 7,590 calls, **25.3h** (1d RPD) | \$0.00 | Std \$1.69 / Batch \$0.85 |
| **2,024** (6,072) | 5,169,853 / 733,979 / 5,903,832 | 6,392 calls, **8.8h** (528.0m) | 11,831 calls, **24.05h** (1443.3m) | 15,180 calls, **50.6h** (2d RPD) | \$0.00 | Std \$3.39 / Batch \$1.69 |

\**Counterfactual Paid Ref* shows what the same valid token volume would cost on Paid Tier `gemini-3.5-flash-lite` (Standard \$0.30/\$2.50 per 1M; Batch \$0.15/\$1.25 per 1M). No paid tier was activated or used.

## 4. Key Feasibility Takeaway

- **Why full 2,024-example (6,072-judgment) Free Tier execution was discontinued:** Under the observed `43.36%` HTTP 503 rate, completing all 6,072 judgments requires ~**11,830 API attempts** and **~24.05 hours** of continuous wall-clock execution (plus manual/automated circuit-breaker restarts), and under pessimistic peak-hour contention reaches **15,180 attempts** (exceeding the 14,400 RPD daily quota) and **~50.6 hours**.
- **Why the 20-example (60-judgment) proof-of-concept is practical:** With 10 `azj_tur` Round 1 judgments already cached, only **50 new live judgments** remain (~97 attempts, **~11.9 minutes** observed; **~4.3 minutes** optimistic; **~25 minutes** pessimistic) at **\$0.00 cost**, while preserving full-dataset (`1,012` items/direction) BLEU, spBLEU, chrF, chrF++, lost-number, LoRA adapter, and cross-group metrics separately.
