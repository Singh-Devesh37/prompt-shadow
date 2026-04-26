# Architecture — prompt-shadow

This document explains how the system works internally: the data flow, why each component is designed the way it is, and what trade-offs were made. It is intended for contributors and engineers who want to understand the system deeply before modifying it.

---

## The one invariant that governs everything

**The user must never wait for the shadow call.**

This is not a performance optimization. It is the entire value proposition. If the shadow call adds latency to the production path, it is no longer shadow testing — it is A/B testing with extra steps and all the associated user risk. Every architectural decision downstream of this invariant exists to enforce it.

The call sequence is strict and must remain strict:

```
1. Interceptor captures the call
2. Primary call executes (production prompt, synchronous, critical path)
3. Response returned to user       ← USER EXPERIENCE ENDS HERE
4. ShadowJob published to Kafka    (microsecond write, NOT the shadow call itself)
5. Kafka consumer fires shadow call asynchronously (user already has response)
6. Both responses stored as a paired record
7. Comparison engine scores offline
```

Steps 1–3 are on the critical path. Steps 4–7 are fully decoupled. Any change that entangles them breaks the system's core promise.

---

## System overview

```
Your application
      │
      ▼
┌──────────────────────────────────┐
│          SDK Interceptor         │  wraps OpenAI / Anthropic SDK methods
│  + Framework Adapters            │  LangChain callbacks / LlamaIndex events
└────────┬─────────────────────────┘
         │  primary call (synchronous, critical path)
         ▼
  Production LLM API ──► response returned to user immediately
         │
         │  ShadowJob serialized to JSON (~200 bytes)
         ▼
┌──────────────────────────────────┐
│           Kafka Topic            │  durable, at-least-once, consumer-group managed
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        Shadow Dispatcher                             │
│                                                                      │
│  backpressure check → sampling → pause gate → circuit breaker        │
│  → rate limiter → budget guard → shadow API call → store ShadowPair  │
└──────────┬───────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────────────────┐
│                    Comparison Engine (offline)                       │
│                                                                      │
│  Tier 1 (every pair, parallel): Structural + BERTScore + NLI + Cost  │
│  Tier 2 (~20% soft-flagged):    MiniCheck factual consistency        │
│  Tier 3 (~5–10% hard/random):   LLM-as-Judge (double-pass)          │
│            │                                                         │
│            ▼                                                         │
│      ComparisonScore rows written to PostgreSQL                      │
└──────────┬───────────────────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────┐
│      Query API       │  Django REST Framework
│  GET /summary        │  GET /deploy-ready    GET /drift
│  GET /divergence     │  GET /regression-summary  ...
└──────────────────────┘
```

---

## Component 1 — SDK Interceptor

**Location:** `prompt_shadow/interceptor/`

The interceptor wraps LLM client objects at the method level. Call sites require zero changes — the wrapped methods are interface-identical to the originals.

### OpenAI (`openai_client.py`)

`chat.completions.create()` is overridden. It calls the real OpenAI SDK synchronously, captures the response (content, finish_reason, model, token counts, latency), then publishes a `ShadowJob` to Kafka.

For streaming responses, the interceptor uses a tee pattern (`stream_tee.py`): `tee_stream()` wraps the original generator. It yields every chunk to the caller unchanged while buffering content, token counts, and finish_reason internally. The Kafka publish happens inside an `on_complete` callback that fires only after the last chunk is yielded — the caller has already received all chunks at that point. Overhead is imperceptible (~1ms for the publish).

### Anthropic (`anthropic_client.py`)

Same pattern over `messages.create()`. Key difference: Anthropic's API accepts the system prompt as a top-level `system=` keyword argument rather than a message with `role: system`. The interceptor normalizes this: the `system=` kwarg is extracted and inserted as `{"role": "system", "content": ...}` at the front of the messages list before storage and before building the shadow job. This keeps all downstream code (substitution, storage, comparison) provider-agnostic.

### Prompt substitution (`prompt_substitution.py`)

`substitute_candidate_prompt(messages, candidate_prompt)` replaces the system message with the candidate prompt. If no system message exists, one is prepended. The original messages array is never mutated — a new list is returned.

`hash_prompt(prompt)` returns the SHA-256 hex digest of the prompt text. This is the canonical identifier for a candidate. The hash is:
- Deterministic — computed client-side, no DB needed
- Prompt-text-only — does not encode model name, provider, or any configuration
- Environment-independent — same prompt → same hash across dev, staging, prod

### Framework adapters (`prompt_shadow/adapters/`)

**LangChain (`langchain.py`)** — two integration points:

`ShadowCallbackHandler` subclasses `BaseCallbackHandler`. `on_llm_start()` captures the messages and start time. `on_llm_end()` extracts the response from `LLMResult`, computes latency, and calls `enqueue_shadow_job()` inside a `threading.Thread` — non-blocking, fire-and-forget. Role names are normalized (`"human"` → `"user"`, `"ai"` → `"assistant"`).

`ShadowLLM` wraps a `BaseChatModel`, overrides `_generate()`. Calls the wrapped model first, then enqueues the job. For teams who prefer composition over callbacks.

**LlamaIndex (`llama_index.py`)** — `ShadowLlamaIndexHandler` subclasses LlamaIndex's `BaseCallbackHandler`. `on_event_start()` captures messages keyed by `event_id`. `on_event_end()` fires after the LlamaIndex response is returned to the caller — it pops the stored event, normalizes the `ChatResponse`, and calls `enqueue_shadow_job()`. Provider detection is best-effort from the model name in `response.raw`.

Both adapters are guarded by `try/except ImportError` at import time — they're importable even without the framework installed, surfacing errors only when actually wired up.

---

## Component 2 — Shadow Dispatcher

**Location:** `prompt_shadow/dispatcher/`

The dispatcher is a Kafka consumer group. It consumes `ShadowJob` messages and executes shadow calls. Every operation is wrapped in a top-level `try/except` — exceptions are logged as warnings and never re-raised. The production system cannot be affected by dispatcher failures.

### ShadowJob (`shadow_job.py`)

The payload published by the interceptor and consumed by the dispatcher:

```
pair_id                  UUID string (pre-generated, used as ShadowPair PK)
model / provider         production model and provider
messages                 original production messages (normalized to role/content list)
candidate_prompt         candidate prompt text
production_prompt_hash   SHA-256 of production system prompt
candidate_prompt_hash    SHA-256 of candidate prompt
production_response      {content, finish_reason, model, prompt_tokens, completion_tokens}
production_latency_ms    int
production_prompt_tokens / production_completion_tokens    int | None
candidate_model          str | None — if set, shadow uses different model
candidate_provider       str | None — if set, shadow uses different provider
extra_kwargs             passthrough kwargs from original call
session_id / turn_index  multi-turn tracking
created_at               ISO timestamp
```

`to_dict()` / `from_dict()` for Kafka serialization. All fields are JSON-safe.

### Kafka Producer (`kafka_producer.py`)

Module-level singleton producer initialized lazily on first use. Config: `acks="all"`, `retries=3`, `linger_ms=5` (5ms batching). `publish_shadow_job()` never raises — logs warning on failure, increments `shadow_jobs_published_total` counter on success.

### Kafka Consumer (`kafka_consumer.py`)

`ShadowConsumer` — at-least-once consumer group.

**Delivery semantics:** `enable_auto_commit=False`. Offsets are committed per-batch after processing. A crash before commit replays the batch. The worker is idempotent on `pair_id` conflicts (UUID is the DB primary key — a duplicate insert fails silently).

**Backpressure handling:** Consumer lag is sampled every 5 seconds. When lag exceeds 1,000 messages behind, 50% of incoming jobs are dropped at the consumer level before reaching the worker. This prevents a slow dispatcher from amplifying lag by making expensive shadow API calls while already behind.

**Dead letter queue:** Jobs that fail after 3 retries are published to a separate DLQ Kafka topic for offline inspection. Intentional drops (sampling, pause, circuit breaker, rate limit, budget exhaustion) are not DLQ'd — they are expected behavior.

**Graceful shutdown:** SIGTERM handler sets a stop event. The run loop finishes the current poll batch, commits Kafka offsets, and exits. No in-flight jobs are silently lost.

### Worker gate chain (`worker.py`)

Every job passes through gates in this order. Each gate can drop the job without error:

```
1. Backpressure check    — applied at consumer level before reaching worker
2. should_sample()       — random() < sample_rate (stateless, ~50ns)
3. Pause gate            — CandidateConfig.is_paused indexed DB read
4. circuit_breaker       — in-memory state check per shadow_provider
5. rate_limiter          — token bucket per shadow_provider
6. budget_guard          — pre-reserve estimated cost, check daily cap
7. Shadow API call       — actual latency (only reaches here if all gates pass)
8. _store_pair()         — write ShadowPair to PostgreSQL
```

**Why this order:** Each gate is cheaper than the ones after it. Sampling is a float comparison. The pause check is a single indexed read. Circuit breaker and rate limiter are in-memory. Budget is a float comparison with a lock. The API call is the only operation with network latency, and it runs only after all cheap gates pass.

**Shadow provider/model routing:**

```
shadow_provider = job.candidate_provider  (or job.provider when not set)
shadow_model    = job.candidate_model     (or job.model when not set)
```

The circuit breaker, rate limiter, cost estimate, and DB storage all use `shadow_provider` / `shadow_model`. An Anthropic model-comparison test does not consume OpenAI circuit breaker tokens or use GPT-4o pricing for cost estimation.

**_call_provider():** Routes to the OpenAI or Anthropic client based on `shadow_provider`. For Anthropic calls, the system message is extracted from the normalized messages list and passed as `system=` kwarg (reversing the normalization done by the interceptor). Both providers' responses are normalized to the same `{content, finish_reason, model, prompt_tokens, completion_tokens}` shape before storage.

**Cost reconciliation:** The budget guard pre-reserves an estimated cost before the call (using model pricing + production token counts as proxy). After the call completes, actual token counts are recorded and the reservation is reconciled against actual spend. This prevents overshoot when concurrent workers all pass the budget check simultaneously.

### Sampling (`sampling.py`)

Stateless per-job `random() < sample_rate`. No coordination between workers. Four dispatcher instances all at `sample_rate=0.25` produce approximately 25% overall shadowing — not 25% per instance.

### Rate limiter (`rate_limiter.py`)

Custom token bucket, ~60 lines. Per-provider. Thread-safe. Refill happens lazily on each `acquire()` call. Capacity is sized for a 10-second burst window. The effective rate is 30% of `rate_limit_rpm` — shadow calls never crowd out production calls on the same API key.

Formula: `effective_rps = (rate_limit_rpm × 0.30) / 60.0`.

No external dependency. Token bucket logic is ~10 lines of arithmetic.

### Circuit breaker (`circuit_breaker.py`)

Per-provider, three states: CLOSED → OPEN → HALF_OPEN → CLOSED.

- Opens after 5 consecutive failures (default)
- Recovery uses **exponential backoff**: `min(base_timeout × 2^consecutive_open_count, max_timeout)`. Default `base_timeout=30s`, `max_timeout=300s`
- First open: 30 s. First probe fails → 60 s. Second probe fails → 120 s. Capped at 300 s.
- `_consecutive_open_count` increments only on probe failures (HALF_OPEN → OPEN). Resets to 0 on success.
- HALF_OPEN: allows one probe request; success → CLOSED

This prevents probe storms during long outages — a provider down for 5 minutes is probed every 5 minutes rather than every 30 seconds.

Per-provider isolation is required: shadow may target a different provider than production. An Anthropic outage must not block OpenAI shadow calls.

### Budget guard (`budget.py`)

`MODEL_PRICING` dict maps model names to (input_price_per_1M, output_price_per_1M). Covers all OpenAI and Anthropic models currently supported; falls back to GPT-4o pricing for unknown models.

`estimate_cost(model, prompt_tokens, completion_tokens)` — arithmetic, <1ms.

`BudgetGuard.check_and_reserve()` — thread-safe lock. Resets automatically at UTC midnight. Returns False when daily cap reached.

---

## Component 3 — Comparison Store

**Location:** `prompt_shadow/store/`

Two tables. The separation is deliberate.

### `shadow_pairs` — hot write path

Written by the dispatcher immediately after the shadow call. Contains the raw request and both responses. Written once, read many times by the comparison engine and query API.

```
id (UUID, PK)                      — pair_id from job
session_id (TEXT, indexed)         — multi-turn grouping
turn_index (INTEGER)               — position within session
production_prompt_hash (TEXT, indexed)
candidate_prompt_hash (TEXT, indexed)
request_payload (JSONB)            — {messages, model, extra_kwargs}
production_response (JSONB)        — {content, finish_reason, model, tokens}
shadow_response (JSONB)            — same shape
production_latency_ms / shadow_latency_ms (INTEGER)
production_prompt_tokens / production_completion_tokens (INTEGER)
shadow_prompt_tokens / shadow_completion_tokens (INTEGER)
production_cost_usd / shadow_cost_usd (DECIMAL 10,6)
shadow_model (TEXT, nullable)      — NULL when shadow used production model
shadow_provider (TEXT, nullable)   — NULL when shadow used production provider
scoring_status (VARCHAR, indexed)  — pending | claimed | scored; select_for_update(skip_locked) on claimed prevents duplicate scoring
is_replay (BOOLEAN, indexed)       — Phase 1.5 replay marker
replay_trigger_pair (FK → self)    — which pair triggered the replay
created_at (TIMESTAMPTZ, indexed, auto)
```

Composite indexes: `(session_id, turn_index)` for session queries; `(candidate_prompt_hash, created_at)` for time-filtered summary queries.

`shadow_model` being nullable encodes a meaningful distinction: null means "same model as production." A single `IS NOT NULL` filter separates model-comparison pairs from prompt-comparison pairs.

### `comparison_scores` — offline scoring output

Written by the comparison engine, asynchronously, after the pair is stored. Never on the hot write path.

```
id (BIGINT, PK, auto)
pair (FK → shadow_pairs, CASCADE)
scorer_name (TEXT, indexed)        — "structural", "bertscore", "nli_contradiction", "cost_delta", "minicheck", "llm_judge"
score (DECIMAL 6,4, nullable)      — 0–1 normalized; NULL when scorer produces no scalar
tier (SMALLINT)                    — 1, 2, or 3
metadata (JSONB)                   — flags, sub-scores, reasoning, routing signals
scored_at (TIMESTAMPTZ, auto)
```

Composite indexes: `(pair, scorer_name)` for per-pair lookups; `(scorer_name, scored_at)` for time-range queries per scorer.

Multiple rows per pair (one per scorer). Adding a new scorer requires only new row types, no schema change.

### `prompt_aliases` — human-readable hash names

```
alias (TEXT, PK, unique)           — "support-v3", "current"
prompt_hash (TEXT, indexed)        — SHA-256 hex, plain text (not a FK)
description (TEXT)
created_at (TIMESTAMPTZ, auto)
```

`prompt_hash` is stored as plain text, not a foreign key. Aliases survive prompt deletion from pairs. Multiple aliases can map to the same hash.

### `alert_rules` — verdict change notifications

```
id (BIGINT, PK, auto)
candidate_prompt_hash (TEXT, indexed)
webhook_url (TEXT)
channel (VARCHAR)                  — "webhook" | "slack"
last_verdict (TEXT, nullable)      — change-detection cursor
last_triggered_at (TIMESTAMPTZ)
is_active (BOOLEAN, indexed)
created_at (TIMESTAMPTZ, auto)
```

`last_verdict` is the baseline. The alert fires only when the new verdict differs from this value and represents a worsening.

### `candidate_configs` — pause/resume state

```
candidate_prompt_hash (TEXT, PK)   — one row per candidate
is_paused (BOOLEAN, indexed)
paused_at (TIMESTAMPTZ, nullable)
pause_reason (TEXT)
created_at / updated_at (TIMESTAMPTZ, auto)
```

Created lazily on first pause/resume action. The worker checks this with a single indexed read before executing any shadow call.

---

## Component 4 — Comparison Engine

**Location:** `prompt_shadow/comparison/`

Offline batch processor. Reads unscored `ShadowPair` rows, runs them through the tiered pipeline, writes results to `comparison_scores`.

### Why a tiered pipeline

The scorers have very different cost/signal tradeoffs:

| Scorer | Latency | Memory | Notes |
|---|---|---|---|
| Structural | < 1ms | negligible | Pure Python regex + heuristics |
| Cost delta | < 1ms | negligible | Arithmetic |
| NLI contradiction | ~100ms | ~400MB | DeBERTa-v3, capped at 200 sentence pairs |
| BERTScore | ~200ms | ~800MB | DeBERTa-large, loaded once |
| MiniCheck | ~500ms | ~1.5GB | Flan-T5-Large, bidirectional |
| LLM-as-Judge | ~2000ms | Ollama process | Double-pass, network call |

Running the LLM judge on every pair would be ~10x slower with marginal additional signal on clean pairs. The tiered design runs fast checks on everything and escalates only where the signal warrants it.

### Tier 1 — runs on every pair, always in parallel

**`StructuralScorer`** — pure Python, no ML models. Detects:
- `refusal_mismatch`: one response is a refusal (regex for "I cannot", "I don't", etc.) and the other is not
- `format_break`: JSON vs prose mismatch, markdown table presence mismatch, code block presence mismatch, list vs prose mismatch
- `length_anomaly`: word count ratio < 0.4 or > 2.5
- `code_block_mismatch`: ``` presence differs
- `json_validity_mismatch`: one is valid JSON, the other is not

Hard flags (routes to Tier 3 direct): `refusal_mismatch`, `format_break`.
Soft flag (routes to Tier 2): `length_anomaly` when ratio < 0.4 or > 2.5.

**`BERTScoreScorer`** — loads `microsoft/deberta-large-mnli` once at startup. Computes precision, recall, F1 between token embeddings of production and shadow responses. Runs in a thread executor to avoid blocking the event loop.
- F1 < 0.85 → route to Tier 2 (soft flag)
- Recall < 0.80 → route to Tier 2 (soft flag)

**`NLIContradictionScorer`** — loads `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`. Splits both responses into sentences. Runs NLI entailment classification on all sentence pairs (capped at 200 pairs to bound latency). Records `has_contradiction=True` if any pair scores > 0.8 on the contradiction label.
- Contradiction score > 0.8 → route to Tier 3 direct (hard flag)

**`CostDeltaScorer`** — arithmetic from model pricing table. Computes `delta_usd` and `delta_pct = (shadow - production) / production`. Score is always 1.0 (cost is informational, not a quality signal). Metadata includes both raw costs and the delta.

### Tier 2 — soft-flagged pairs only

**`MiniCheckScorer`** — `lytang/MiniCheck-Flan-T5-Large` (770M params). Bidirectional factual consistency:
- Forward pass: are candidate claims supported by the production response as document? Catches hallucinations in the candidate.
- Backward pass: are production claims present in the candidate? Catches omissions.

Support rate threshold: 0.70. Below this, routes to Tier 3 (the factual inconsistency is significant enough for judge review).

### Tier 3 — hard flags + 5% random baseline

**`LLMJudgeScorer`** — Ollama (local, default) or OpenAI API.

Double-pass with position bias mitigation: runs the judgment twice — once with `(production=A, candidate=B)` and once with `(production=B, candidate=A)`. Scores are averaged. This eliminates the well-documented position bias where LLM judges systematically prefer whichever response is presented first. Implemented at zero additional cost (two calls instead of one, but Ollama is free locally).

Evaluates: correctness, completeness, clarity, helpfulness (each 1–5). Regression threshold: a drop of 2+ points on any criterion. Returns `regression_detected`, `regression_score`, and `reason` as free text.

**Why not PoLL (Panel of LLMs):** PoLL uses multiple different judge models to reduce individual-model bias. At shadow testing scale this multiplies cost by 3–5x. Double-pass eliminates the specific bias that matters most (position) at zero additional cost. Swapping the judge model is a one-line config change if individual-model bias is a concern.

### Routing (`routing.py`)

```
Priority 1 — hard flags → TIER_3 direct (skip Tier 2)
  any scorer with route_to_next_tier=True AND reason in:
    "refusal_mismatch"   — one response refuses, other does not
    "nli_contradiction"  — NLI score > 0.8
    "format_break"       — markdown/JSON/code structure differs

Priority 2 — soft flags → TIER_2
  bertscore.route_to_next_tier (F1 < 0.85 or recall < 0.80)  → "semantic_drift"
  structural.length_ratio < 0.4 or > 2.5                      → "length_anomaly"

Priority 3 — random baseline → TIER_3
  random() < 0.05  → "random_sample"

Default → CLEAN  (Tier 1 scores only)
```

### Scorer interface (`base_scorer.py`)

```
BaseScorer (ABC)
  score(pair: ShadowPairDTO) -> ScorerResult   [abstract, async]
  name: str                                     [abstract property]
  tier: ScorerTier                              [abstract property — TIER_1 / TIER_2 / TIER_3]
```

`ScorerResult` fields: `scorer_name`, `tier`, `score` (0–1), `flags` (list[str]), `metadata` (dict), `route_to_next_tier` (bool), `route_reason` (str | None).

`ShadowPairDTO` is a provider-agnostic view of the pair: `pair_id`, `production_content`, `candidate_content`, `user_query`, `model`, `candidate_prompt_hash`, optional token counts and session fields.

### Multi-turn replay (`replay.py`)

`IncrementalReplayEngine` is triggered when `enable_incremental_replay=True` and the shadow response at turn N has BERTScore F1 < `replay_divergence_threshold`. It replays turns N+1 onward using the shadow response history, answering: "if the candidate prompt had been active from the start of this conversation, how would subsequent turns have gone?"

Without replay, each turn is evaluated in isolation against the production-prompt history — which doesn't match how the candidate would actually behave in a live conversation. Replay gives a realistic multi-turn signal at the cost of additional API calls.

Anthropic prompt caching (`cache_control` headers) is applied to the shared conversation prefix to reduce replay token cost by 50–80%.

---

## Component 5 — Query API

**Location:** `prompt_shadow/api/`

Django REST Framework. All endpoints are read-only except `/aliases` (CRUD), `/alerts` (CRUD), `/candidates` (state mutations), and `/export` (action).

### Alias resolver (`store/alias_resolver.py`)

`resolve_candidate_hash(raw_param)` is called at the top of every view that accepts `candidate_hash` before any DB query. If the parameter is a 64-char hex string, it passes through unchanged. Otherwise it is treated as an alias: the in-process TTL cache is checked first (60 s TTL), and the DB is queried only on a cache miss. Cache entries are invalidated immediately on `DELETE /aliases/{alias}`. Returns `(resolved_hash, error_msg | None)`. All views treat alias resolution transparently — no view needs to know about aliases.

### Verdict computation (`alerting/verdict.py`)

`compute_verdict_for_hash(candidate_hash)` is the single authoritative function for computing a verdict. Both the `/summary` HTTP view and the alert detector call this same function — they cannot diverge.

Single DB pass: loads all `ShadowPair` rows for the hash and all associated `ComparisonScore` rows in two queries. Rates are computed in Python from the metadata flags. Significance (Wilson CI + z-test) is computed inline.

Returns a dict including:
- `verdict`, `total_pairs`, `scored_pairs`, `metrics`, `significance_note`
- `shadow_model` / `shadow_provider` — from the most recent non-null pair (model comparison context)
- `readiness` — confidence countdown (traffic rate from last 6h, ETA to 50 and 200 pairs)

### Statistical significance (`comparison/significance.py`)

**Wilson score CI** over normal approximation:
- Normal approximation (`p ± 1.96 × sqrt(p(1-p)/n)`) produces intervals outside [0,1] at boundary rates and small N — e.g. at contradiction_rate = 0.007 with n=100, the lower bound is negative (nonsensical).
- Wilson CI stays in [0,1] and is accurate at all boundary conditions.

**One-sided z-test**: H0 = "true rate ≤ threshold." Significant = p < 0.05. A rate exceeding the UNSAFE threshold but not reaching p < 0.05 is downgraded from `UNSAFE` to `REVIEW_REQUIRED`.

**Thresholds:**
- `MIN_PAIRS_FOR_VERDICT = 50` — below this: `INSUFFICIENT_DATA`
- `MIN_JUDGED_FOR_VERDICT = 20` — judge runs on ~5–10% of pairs; 20 judged pairs needs ~200–400 total
- `MIN_PAIRS_HIGH_CONFIDENCE = 200` — used in deploy-ready checklist and readiness countdown

### Deploy-ready (`api/views/deploy_ready.py`)

Seven checklist items built from `compute_verdict_for_hash()` output:

1. `sufficient_data` — `pairs_collected >= MIN_PAIRS_HIGH_CONFIDENCE`
2. `verdict_safe` — `verdict == "SAFE"`
3. `no_contradictions` — `contradiction_rate <= 0.02`
4. `no_format_regressions` — `format_regression_rate <= 0.01`
5. `no_refusal_mismatches` — `refusal_mismatch_rate <= 0.01`
6. `semantic_similarity` — `avg_bertscore_f1 >= 0.88`
7. `cost_acceptable` — `avg_cost_delta_pct <= 20.0`

`overall` logic:
- `NEEDS_MORE_DATA` — verdict not yet ready, or `sufficient_data` check fails
- `READY` — all seven checks pass
- `NOT_READY` — sufficient data but one or more metric checks fail

The `NOT_READY` / `NEEDS_MORE_DATA` distinction is meaningful: the first means "your candidate has problems to fix," the second means "ask me again once you have more traffic."

### Drift (`api/views/drift.py`)

Per-bucket DB queries: each time bucket runs its own range-filtered `COUNT` + `AVG` query against `shadow_pairs` and `comparison_scores`. Data transfer is O(1) per bucket regardless of pair count — the DB returns only aggregated scalars, never individual rows. Total query count is `n_buckets + 1` (one range query per bucket, plus the pair-count guard).

Trend detection: OLS slope over per-bucket BERTScore F1 values. Threshold ±0.005 per bucket — smaller slopes are treated as noise and reported as `stable`. No scipy dependency — implemented in ~8 lines using `statistics.mean()`.

JSONB aggregations (`has_contradiction`, `flags` array) use PostgreSQL containment operators (`@>`) for zero row transfer. SQLite (used in tests) falls back to Python-side counting over the scorer-filtered rows.

### Alerting (`alerting/detector.py` + `alerting/dispatcher.py`)

`check_and_alert(rule)` — per-rule verdict check cycle:
1. Compute current verdict with `compute_verdict_for_hash()`
2. Compare to `rule.last_verdict`
3. First-run baseline: if `last_verdict` is None, record current verdict without alerting (prevents noise alert on rule registration)
4. Fires only when the verdict worsens — an improvement from UNSAFE to SAFE does not re-trigger

`VERDICT_ORDER = ["SAFE", "REVIEW_REQUIRED", "UNSAFE", "INSUFFICIENT_DATA"]`

A verdict is "worse" when its index in this list is higher than the stored baseline.

`dispatch_alert()` supports two channels:
- `webhook`: POST with JSON payload `{candidate_hash, previous_verdict, current_verdict, metrics, timestamp}`
- `slack`: Block Kit format — verdict badge, metric table, link to `/summary`

Both use httpx, 5s timeout, 2 retries, swallow all exceptions. Alert delivery is best-effort — a down webhook cannot affect shadow test operation.

---

## Design decisions

### Kafka over in-process asyncio queue

**Why:** Kafka provides four things an asyncio queue cannot:
1. **Durability** — a process crash does not lose the job queue; Kafka retains unacknowledged messages
2. **DLQ** — failed jobs have a first-class dead letter topic for inspection
3. **Consumer groups** — multiple dispatcher instances automatically share load
4. **Lag visibility** — consumer lag is a standard Kafka metric; in-process queues are invisible

**Trade-off:** Kafka requires its own infrastructure. Mitigated by the included Docker Compose with KRaft mode (no ZooKeeper needed).

### Django + DRF over FastAPI + SQLAlchemy

**Why:**
- Django migrations run `makemigrations` to auto-detect model changes — more ergonomic than Alembic
- `ModelSerializer` reduces query-API boilerplate significantly
- Django admin for free — useful for inspecting pairs and alert rules during development

**Trade-off:** Django's ORM is synchronous. Acceptable for the query API (low QPS, developer-facing). The hot path (Kafka consumer, LLM calls) uses asyncio independently.

### Two separate tables (pairs vs scores)

**Why:** The dispatcher writes `shadow_pairs` at shadow call time. The comparison engine writes `comparison_scores` minutes or hours later. They must not block each other. A pair can have 1–4 score rows depending on routing. A single-table design would require either nullable columns per scorer (fragile) or a denormalized JSON blob (hard to query).

Adding a new scorer requires only new row types — no schema change.

### SHA-256 prompt hashing

**Why:** Two independent deployments testing the same candidate prompt must produce the same hash. The hash is computed client-side from prompt text alone — no DB lookup needed. Deterministic across environments.

**Constraint:** Model name is not encoded in the hash. Two runs testing the same prompt against different models share the same hash. Aliases exist to provide human-readable labels for these test contexts.

### Silent failure throughout the shadow path

**Why:** The shadow system is observational. A scorer bug, a Kafka hiccup, an Anthropic outage — none of these should affect the application that's using the library. All shadow errors are logged as warnings and counted in Prometheus. The caller never sees them.

**Where this applies:** `ShadowClient` wraps the Kafka publish in `try/except`. `ShadowWorker.execute()` wraps `_execute()` in `try/except`. Alert dispatcher swallows webhook failures. Export view swallows per-row failures and returns `failed_count`.

### Custom token bucket rate limiter

**Why:** The implementation is ~60 lines. It tracks one counter per provider, refills at a fixed rate, and is thread-safe. Any general-purpose library would add more complexity than it removes for this specific use case. Fewer dependencies, fewer supply chain risks.

### Wilson CI over normal approximation

**Why:** Normal approximation `p ± 1.96 × sqrt(p(1-p)/n)` breaks down at low rates and small N — exactly the regime for metrics like contradiction_rate (typically < 5%, meaningful at N=50–200). At these parameters it produces negative lower bounds. Wilson CI always stays in [0,1] and is well-calibrated.

### Per-provider circuit breaker

**Why:** Shadow calls can target a different provider than production (Phase 2H). The circuit breaker must be keyed on the shadow provider. An Anthropic outage must not block OpenAI shadow calls, and vice versa.

### Double-pass LLM judge over PoLL

**Why:** PoLL (Panel of LLMs) uses 3–5 different judge models to reduce individual-model bias. At shadow testing scale this multiplies per-pair cost by 3–5x. Double-pass (same model, reversed position) eliminates position bias — the dominant source of judge unreliability — at zero additional token cost. Swapping the judge model is a one-line configuration change for teams with concerns about single-model bias.

---

## Database migrations

| Migration | Added |
|---|---|
| `0001_initial.py` | `shadow_pairs`, `comparison_scores` |
| `0002_shadowpair_replay_fields.py` | `is_replay`, `replay_trigger_pair` FK on `shadow_pairs` |
| `0003_prompt_alias.py` | `prompt_aliases` table |
| `0004_alert_rule.py` | `alert_rules` table |
| `0005_shadowpair_shadow_model.py` | `shadow_model`, `shadow_provider` nullable fields on `shadow_pairs` |
| `0006_candidate_config.py` | `candidate_configs` table |
| `0007_shadowpair_scoring_status.py` | `scoring_status` field on `shadow_pairs` (`pending → claimed → scored` lifecycle for concurrent scoring workers) |

---

## Prometheus metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `shadow_jobs_published_total` | Counter | `provider` | Jobs published to Kafka per provider |
| `shadow_job_latency_ms` | Histogram | `provider`, `model` | Shadow call duration (buckets: 50ms–10s) |
| `shadow_budget_spent_usd` | Gauge | — | Current daily shadow spend |
| `shadow_circuit_breaker_state` | Gauge | `provider` | 0 = closed, 1 = half-open, 2 = open |
| `shadow_pairs_stored_total` | Counter | — | Pairs written to the database |
| `shadow_consumer_lag_messages` | Gauge | — | Kafka consumer lag (messages behind head) |

All metrics degrade to no-ops if `prometheus_client` is not installed.

---

## Complete file map

```
prompt_shadow/
├── config.py                          ShadowConfig dataclass (all user-facing knobs)
├── client.py                          ShadowClient — auto-detects provider, wires interceptor
├── metrics.py                         All 6 Prometheus metric definitions + no-op stubs
├── logging_context.py                 ContextVar-based correlation ID (pair_id, session_id, candidate_hash) + JobContextFilter
│
├── interceptor/
│   ├── openai_client.py               Wraps chat.completions.create; streaming tee support
│   ├── anthropic_client.py            Wraps messages.create; normalizes system= kwarg
│   ├── prompt_substitution.py         substitute_candidate_prompt() + hash_prompt()
│   └── stream_tee.py                  tee_stream() — yields to caller, publishes after last chunk
│
├── adapters/
│   ├── _common.py                     enqueue_shadow_job() + resolve_kafka() shared utilities
│   ├── langchain.py                   ShadowCallbackHandler + ShadowLLM
│   └── llama_index.py                 ShadowLlamaIndexHandler (on_event_start/end hooks)
│
├── dispatcher/
│   ├── shadow_job.py                  ShadowJob dataclass + to_dict/from_dict
│   ├── kafka_producer.py              Singleton producer; publish_shadow_job()
│   ├── kafka_consumer.py              ShadowConsumer: at-least-once, backpressure, DLQ, shutdown
│   ├── worker.py                      Gate chain + provider routing + storage
│   ├── circuit_breaker.py             CircuitBreakerRegistry; per-provider state machine
│   ├── sampling.py                    should_sample() — stateless random gate
│   ├── rate_limiter.py                TokenBucket + RateLimiter (30% of rate_limit_rpm)
│   └── budget.py                      BudgetGuard + estimate_cost() + MODEL_PRICING table
│
├── store/
│   ├── models.py                      ShadowPair, ComparisonScore, PromptAlias,
│   │                                  AlertRule, CandidateConfig
│   ├── repository.py                  get_session_turns() + store_replay_pair()
│   ├── alias_resolver.py              resolve_candidate_hash() used by all views
│   └── migrations/                    0001 through 0006
│
├── comparison/
│   ├── base_scorer.py                 BaseScorer ABC + ScorerResult + ShadowPairDTO
│   ├── pipeline.py                    ComparisonPipeline orchestrator + PipelineResult
│   ├── routing.py                     route() — hard/soft flag decision tree
│   ├── replay.py                      IncrementalReplayEngine (Phase 1.5)
│   ├── significance.py                wilson_ci(), proportion_z_test(), MIN_PAIRS_* constants
│   └── scorers/
│       ├── structural.py              Pure Python: refusal/format/length/code/JSON checks
│       ├── bertscore.py               deberta-large-mnli P/R/F1; thread executor
│       ├── nli.py                     DeBERTa-v3-NLI; per-sentence, capped at 200 pairs
│       ├── cost.py                    Token cost arithmetic; MODEL_PRICING lookup
│       ├── minicheck.py               Flan-T5-Large; bidirectional forward+backward
│       └── llm_judge.py               Ollama/API judge; double-pass position bias mitigation
│
├── alerting/
│   ├── verdict.py                     compute_verdict_for_hash(); SAFE/UNSAFE thresholds
│   ├── detector.py                    check_and_alert(); run_check_cycle()
│   └── dispatcher.py                  Webhook + Slack delivery (httpx, 2 retries, swallow)
│
├── export/
│   ├── base_exporter.py               BaseExporter ABC + ExportResult dataclass
│   ├── braintrust.py                  Braintrust dataset/insert format
│   └── langsmith.py                   LangSmith examples/bulk format
│
├── api/
│   ├── serializers.py                 All DRF serializers (20+ classes)
│   ├── urls.py                        22 URL patterns
│   └── views/
│       ├── summary.py                 GET /summary
│       ├── deploy_ready.py            GET /deploy-ready
│       ├── regression_summary.py      GET /regression-summary
│       ├── divergence.py              GET /divergence
│       ├── drift.py                   GET /drift
│       ├── cost_projection.py         GET /cost-projection
│       ├── format_regressions.py      GET /format-regressions
│       ├── pairs.py                   GET /pairs + GET /pairs/{id}
│       ├── sessions.py                GET /sessions/{id}/pairs
│       ├── aliases.py                 GET/POST /aliases + DELETE /aliases/{alias}
│       ├── alerts.py                  GET/POST /alerts + DELETE /alerts/{id}
│       ├── candidates.py              GET /status + POST /pause + POST /resume
│       ├── export.py                  POST /export
│       ├── health.py                  GET /health
│       └── prometheus.py              GET /metrics
│
└── management/commands/
    └── run_alert_checker.py           Django management command; --interval, --once flags
```
