# prompt-shadow

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-426%20passing-brightgreen)
![Django 6.0](https://img.shields.io/badge/django-6.0-green)
![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

**Shadow test your LLM prompts and models against real production traffic — zero user impact, zero risk.**

Intercept production OpenAI / Anthropic calls, silently replay the same request with a candidate prompt or a different model, store both responses, score the differences offline, and get a statistically grounded ship/no-ship verdict before any user is affected.

> **Shadow testing is not A/B testing.** Users never see the candidate prompt. It validates *before* user exposure, not instead of it.

---

## The problem it solves

You have a new system prompt. Or you want to migrate from GPT-4o to Claude. You cannot swap it in production and hope — but offline evals on synthetic data routinely pass prompts that fail on real traffic (distribution mismatch, edge-case phrasing, implicit format assumptions users have). Shadow testing threads this needle: run both prompts simultaneously against real production requests, compare the responses offline, and answer the question *"is this candidate safe to ship?"* with statistical confidence.

### The one invariant that governs everything

```
1. Interceptor captures the call
2. Primary call executes  →  response returned to user   ← USER EXPERIENCE ENDS HERE
3. ShadowJob published to Kafka                          (microsecond, not the shadow call)
4. Consumer fires shadow call asynchronously             (user already has their answer)
5. Both responses stored as a paired record
6. Comparison engine scores offline
```

If the shadow call adds latency to the production response, it is no longer shadow testing — every architectural decision in this project exists to enforce that invariant.

---

## Architecture

```
Your application
      │
      ▼
┌────────────────────────────────┐
│        SDK Interceptor         │  wraps OpenAI / Anthropic clients (drop-in)
│  + LangChain / LlamaIndex      │  framework adapters (callbacks / events)
└────────┬───────────────────────┘
         │  primary call (synchronous, critical path)
         ▼
  Production LLM  ──►  response returned to caller immediately
         │
         │  ShadowJob → Kafka  (~200 bytes, <1 ms)
         ▼
┌──────────────────────────────────────────────────────────┐
│                   Shadow Dispatcher                      │
│  backpressure → sampling → pause gate → circuit breaker  │
│  → rate limiter → budget guard → shadow API call → store │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌──────────────────────────────────────────────────────────┐
│              Comparison Engine  (offline)                │
│  Tier 1 (every pair): Structural + BERTScore + NLI + Cost│
│  Tier 2 (~20% soft-flagged): MiniCheck                   │
│  Tier 3 (~5–10% hard/random): LLM-as-Judge (double-pass) │
└──────────┬───────────────────────────────────────────────┘
           │
           ▼
┌────────────────────┐
│     Query API      │  Django REST Framework — 22 endpoints
│  GET /summary      │  GET /deploy-ready    GET /drift    ...
└────────────────────┘
```

**Five components:**

| Component | Location | Role |
|---|---|---|
| SDK Interceptor | `interceptor/` | Wraps OpenAI/Anthropic SDK methods; tee-streams responses |
| Shadow Dispatcher | `dispatcher/` | Kafka consumer; gate chain; shadow API call execution |
| Comparison Store | `store/` | PostgreSQL + JSONB via Django ORM; two decoupled tables |
| Comparison Engine | `comparison/` | Adaptive tiered pipeline; six scorers; async orchestration |
| Query API | `api/` | DRF endpoints; verdict computation; statistical significance |

---

## Engineering decisions worth discussing

These are the non-obvious choices. If you read the code, these are the questions to ask.

**1. Kafka over an in-process asyncio queue**
Durability. An asyncio queue lives in memory — a crash loses the entire job queue. Kafka retains unacknowledged messages, supports a dead letter topic for inspection, and enables multiple dispatcher processes to share load via consumer groups. The operational cost (Docker Compose included) is justified by the guarantee.

**2. Wilson score CI over normal approximation for significance**
Normal approximation (`p ± 1.96 × sqrt(p(1-p)/n)`) produces negative lower bounds at low rates and small N — exactly the regime for metrics like contradiction_rate (typically < 5%, meaningful at N=50–200). Wilson CI is always in [0,1] and well-calibrated at boundary conditions. A rate that exceeds the UNSAFE threshold but hasn't reached p < 0.05 is downgraded from `UNSAFE` to `REVIEW_REQUIRED` rather than triggering a false alarm.

**3. Tiered comparison pipeline (offline three tiers)**
Running the LLM judge on every pair would be ~10× slower with marginal additional signal on clean pairs. BERTScore + NLI run on every pair (cheap, always informative). MiniCheck escalates borderline pairs (soft flags). The judge runs only on hard flags and a 5% random baseline. Per-pair cost is $0 when using Ollama locally.

**4. Double-pass LLM judge over a judge panel**
PoLL (Panel of LLMs) uses 3–5 different judge models to reduce individual-model bias. At shadow testing scale this multiplies cost by 3–5×. Double-pass (same model, reversed position) eliminates position bias — the dominant source of judge unreliability — at zero additional cost. Swapping the judge model is a one-line config change for teams with single-model-bias concerns.

**5. Circuit breaker with exponential backoff**
A fixed 60-second recovery window fires one probe per minute during a 10-minute outage — 10 unnecessary shadow API calls. The circuit breaker uses `min(base_timeout × 2^consecutive_probe_failures, max_timeout)` (30s → 60s → 120s → 300s). A provider that has been down for 5 minutes is probed every 5 minutes, not every 60 seconds.

**6. `select_for_update(skip_locked=True)` for concurrent scoring workers**
Without a claim lock, N scoring workers polling the same `candidate_prompt_hash` will all read the same unscored pairs and compute duplicate scores. `select_for_update(skip_locked=True)` inside a transaction atomically transitions pairs `pending → claimed` — other workers skip locked rows. After scores are written, `mark_scored()` transitions to `scored`. Zero duplicate work under arbitrary concurrency.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.12 | Target stack for this portfolio project |
| Message queue | Kafka (KRaft, no ZooKeeper) | Durable delivery, DLQ, consumer groups |
| Database | PostgreSQL + JSONB | JSONB containment queries for O(1) metric aggregation |
| ORM / migrations | Django ORM + migrations | Auto-detects model changes; no manual Alembic scripts |
| API framework | Django REST Framework | ModelSerializer reduces endpoint boilerplate |
| Semantic scorer | BERTScore (`deberta-large-mnli`, ~800MB) | State-of-the-art token-level semantic similarity |
| Contradiction scorer | NLI (`DeBERTa-v3-base-mnli`, ~400MB) | Sentence-level contradiction detection |
| Factual scorer | MiniCheck (`Flan-T5-Large`, ~1.5GB) | Bidirectional factual consistency; escalation only |
| Judge scorer | LLM-as-Judge via Ollama / OpenAI | Double-pass bias mitigation; free locally |
| Observability | Prometheus + structured logging (`ContextVar`) | Correlation IDs across the full job lifecycle |
| Testing | pytest + pytest-django | 426 tests; SQLite for unit, Django test DB for integration |

---

## Quick start

```bash
git clone https://github.com/deveshsingh/prompt-shadow
cd prompt-shadow

# Start infrastructure
cp .env.example .env          # add API keys
docker compose up -d          # Postgres + Kafka (KRaft)

# Install and migrate
pip install -e ".[dev]"
python manage.py migrate

# Run the API
python manage.py runserver

# Run background workers (separate terminals)
python manage.py run_kafka_consumer    # shadow call executor
python manage.py run_alert_checker     # verdict-change alerting (optional)
```

### Run the test suite

```bash
pytest                           # 435 tests, ~2 seconds
pytest tests/test_api.py -v      # API integration tests only
pytest tests/test_dispatcher.py  # dispatcher / circuit breaker / worker tests only
```

---

## Integration

**OpenAI — drop-in replacement**

```python
from prompt_shadow import ShadowClient, ShadowConfig
from openai import OpenAI

config = ShadowConfig(
    candidate_prompt="You are a concise support agent. Answer in 2-3 sentences.",
    sample_rate=0.20,       # shadow 20% of production traffic
    daily_budget_usd=5.00,  # hard spend cap; resets at midnight UTC
)

client = ShadowClient(primary_client=OpenAI(api_key="..."), config=config)

# Interface-identical to the OpenAI client — no other code changes required
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What is your return policy?"}],
)
# ↑ User receives the production response immediately.
# Shadow job is queued to Kafka. Dispatcher fires asynchronously.
```

**Anthropic**

```python
from anthropic import Anthropic

client = ShadowClient(primary_client=Anthropic(api_key="..."), config=config)
response = client.messages.create(model="claude-sonnet-4-6", messages=[...])
```

**LangChain**

```python
from prompt_shadow.adapters.langchain import ShadowCallbackHandler
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o", callbacks=[ShadowCallbackHandler(config=config)])
# or: ShadowLLM(base_llm=ChatOpenAI(...), config=config) for composition
```

**LlamaIndex**

```python
from prompt_shadow.adapters.llama_index import ShadowLlamaIndexHandler
from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager

Settings.callback_manager = CallbackManager([ShadowLlamaIndexHandler(config=config)])
```

```bash
pip install "prompt-shadow[langchain]"
pip install "prompt-shadow[llama-index]"
```

---

## Model comparison

The same integration supports model migration testing without changing your prompt:

```python
config = ShadowConfig(
    candidate_prompt="You are a helpful assistant.",   # unchanged from production
    candidate_model="claude-opus-4-7",
    candidate_provider="anthropic",
    sample_rate=0.10,
    daily_budget_usd=20.00,
)
```

Three use cases from one feature:
- **Same model, different prompt** — prompt validation (the original use case)
- **Different model, same prompt** — model migration testing (GPT-4o → Claude)
- **Different model, different prompt** — combined change validation

---

## Comparison pipeline

Every shadow pair runs through a tiered scoring pipeline — cheap checks always run, expensive ones only where the signal warrants it.

| Tier | Scorer | Runs on | Latency | Memory |
|---|---|---|---|---|
| 1 | Structural (pure Python) | every pair | < 1 ms | negligible |
| 1 | Cost delta (arithmetic) | every pair | < 1 ms | negligible |
| 1 | NLI contradiction (DeBERTa-v3) | every pair | ~100 ms | ~400 MB |
| 1 | BERTScore (DeBERTa-large) | every pair | ~200 ms | ~800 MB |
| 2 | MiniCheck (Flan-T5-Large) | soft-flagged ~20% | ~500 ms | ~1.5 GB |
| 3 | LLM-as-Judge, double-pass | hard flags + 5% random | ~2 s | Ollama |

**Routing:**

```
Hard flags → Tier 3 direct (skip Tier 2)
  refusal_mismatch    one response refuses, the other does not
  nli_contradiction   NLI score > 0.8 on any sentence pair
  format_break        markdown / JSON / code block presence differs

Soft flags → Tier 2
  bertscore F1 < 0.85 or Recall < 0.80   →  "semantic_drift"
  length ratio < 0.4 or > 2.5            →  "length_anomaly"

Random baseline → 5% of all pairs → Tier 3 (position-bias-corrected judgment)
```

Tier 1 scorers run in parallel via `asyncio.gather(return_exceptions=True)`. A single scorer failure returns a fallback `ScorerResult` and routes to the next tier — no pair is silently dropped.

---

## Verdict thresholds

| Metric | SAFE | UNSAFE | REVIEW_REQUIRED |
|---|---|---|---|
| NLI contradiction rate | < 2% | > 5% | between |
| Format regression rate | < 1% | > 5% | between |
| Refusal mismatch rate | < 1% | > 5% | between |
| Judge regression rate | < 3% of judged | > 10% | between |
| Avg BERTScore F1 | > 0.88 | — | < 0.88 |

Every rate metric is accompanied by a **95% Wilson score confidence interval** and a one-sided z-test against the UNSAFE threshold. A rate that exceeds the UNSAFE threshold but has not yet reached p < 0.05 is downgraded from `UNSAFE` to `REVIEW_REQUIRED`. Below 50 pairs the verdict is always `INSUFFICIENT_DATA`.

---

## Checking the verdict

**Aggregate summary**

```bash
curl "http://localhost:8000/summary?candidate_hash=<hash>"
# or use an alias: curl ".../summary?candidate_hash=support-v3"
```

```json
{
  "verdict": "SAFE",
  "total_pairs": 2841,
  "metrics": {
    "avg_bertscore_f1": 0.921,
    "contradiction_rate": 0.007,
    "format_regression_rate": 0.000,
    "significance": {
      "contradiction_rate": { "ci_lower": 0.004, "ci_upper": 0.013, "p_value": 0.38, "is_significant": false }
    }
  },
  "readiness": { "is_verdict_ready": true, "is_high_confidence": true, "traffic_rate_per_hour": 118.4 }
}
```

**Binary ship decision**

```bash
curl "http://localhost:8000/deploy-ready?candidate_hash=<hash>"
```

```json
{
  "overall": "READY",
  "checklist": [
    { "check": "sufficient_data",       "passed": true,  "detail": "2841 pairs collected (≥200 required)" },
    { "check": "verdict_safe",          "passed": true,  "detail": "Current verdict: SAFE" },
    { "check": "no_contradictions",     "passed": true,  "detail": "Contradiction rate 0.70% (≤2%)" },
    { "check": "no_format_regressions", "passed": true,  "detail": "Format regression rate 0.00% (≤1%)" },
    { "check": "semantic_similarity",   "passed": true,  "detail": "Avg BERTScore F1 0.921 (≥0.88)" },
    { "check": "cost_acceptable",       "passed": true,  "detail": "Avg cost delta -3.2%" }
  ]
}
```

**Drift over time** — cumulative averages hide regressions that started recently:

```bash
curl "http://localhost:8000/drift?candidate_hash=<hash>&window=48h&buckets=12"
# Returns per-bucket F1, contradiction rate, verdict + OLS trend: "stable" | "degrading" | "improving"
```

**Regression breakdown** — when a verdict is UNSAFE, see exactly which pairs failed and why:

```bash
curl "http://localhost:8000/regression-summary?candidate_hash=<hash>"
# Returns failing metrics + up to 3 example pairs per metric
```

---

## Operational features

### Prompt version aliases

```bash
# Register a human-readable name (hash is computed from prompt text, never required from caller)
curl -X POST http://localhost:8000/aliases \
     -d '{"alias": "support-v3", "prompt": "<full text>", "description": "Concise 2-sentence variant"}'

# Use alias anywhere a candidate_hash is accepted
curl "http://localhost:8000/summary?candidate_hash=support-v3"
```

Alias lookups are cached in-process with a 60-second TTL. Cache entries are invalidated immediately on DELETE.

### Pause / resume

```bash
curl -X POST http://localhost:8000/candidates/<hash>/pause \
     -d '{"reason": "contradiction rate spiked"}'
curl -X POST http://localhost:8000/candidates/<hash>/resume
```

The pause check runs inside the dispatcher gate chain before any API call — no budget is consumed.

### Regression alerting

```bash
curl -X POST http://localhost:8000/alerts \
     -d '{"candidate_prompt_hash": "<hash>", "webhook_url": "https://hooks.slack.com/...", "channel": "slack"}'

python manage.py run_alert_checker --interval=300   # every 5 min
python manage.py run_alert_checker --once            # single cycle for cron
```

Fires only when the verdict *worsens*. The first observation sets a silent baseline.

### Multi-turn session tracking

```python
config = ShadowConfig(
    candidate_prompt="...",
    session_id="user-session-abc123",
    enable_incremental_replay=True,       # opt-in
    replay_divergence_threshold=0.80,     # replay when BERTScore F1 < 0.80
)
```

When divergence is detected at turn N, the engine replays turns N+1 onward using the shadow history — giving a realistic multi-turn signal, not just isolated turn comparisons. Anthropic prompt caching reduces replay token cost by 50–80%.

### Export to Braintrust / LangSmith

```bash
curl -X POST http://localhost:8000/export \
     -d '{"candidate_hash": "<hash>", "platform": "braintrust", "dataset_id": "my-dataset", "limit": 500}'
```

---

## Observability

### Prometheus metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `shadow_jobs_published_total` | Counter | `provider` | Jobs published to Kafka |
| `shadow_job_latency_ms` | Histogram | `provider`, `model` | Shadow call latency (50ms–10s buckets) |
| `shadow_budget_spent_usd` | Gauge | — | Current daily shadow spend |
| `shadow_circuit_breaker_state` | Gauge | `provider` | 0 = closed, 1 = half-open, 2 = open |
| `shadow_pairs_stored_total` | Counter | — | Pairs written to the database |
| `shadow_consumer_lag_messages` | Gauge | — | Kafka consumer lag |

Available at `GET /metrics`. All metrics degrade to no-ops if `prometheus_client` is not installed.

### Structured logging with correlation IDs

Every log line emitted by `prompt_shadow.*` loggers is automatically annotated with `pair_id`, `session_id`, and `candidate_hash` via a `ContextVar`-based `JobContextFilter`. Context is set at message receipt (consumer) and job entry (worker), so a single `grep pair_id=<uuid>` traces a job's full journey across the system.

```
[INFO] prompt_shadow.dispatcher.worker shadow call failed pair_id=abc provider=openai: timeout
       [pair=abc session=sess-1 candidate=a3f8...]
```

---

## API reference

**Verdict and metrics**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/summary?candidate_hash=` | Verdict + aggregate metrics + 95% Wilson CI + readiness countdown |
| `GET` | `/deploy-ready?candidate_hash=` | Binary ship decision with 7-item checklist |
| `GET` | `/regression-summary?candidate_hash=` | Failing metrics breakdown + example pairs |
| `GET` | `/drift?candidate_hash=&window=&buckets=` | Time-bucketed metrics + OLS trend |
| `GET` | `/divergence?candidate_hash=&threshold=` | Pairs below BERTScore threshold (human review list) |
| `GET` | `/cost-projection?candidate_hash=` | Projected monthly cost delta |

**Pairs and sessions**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/pairs?candidate_hash=` | Paginated pair list |
| `GET` | `/pairs/{id}` | Full pair detail including all scorer results |
| `GET` | `/format-regressions?candidate_hash=` | Pairs with structural format failures |
| `GET` | `/sessions/{session_id}/pairs` | All pairs in a multi-turn session |

**Operations**

| Method | Endpoint | Description |
|---|---|---|
| `GET/POST` | `/aliases` | List / register alias → prompt hash |
| `DELETE` | `/aliases/{alias}` | Remove alias (pairs are untouched) |
| `GET/POST` | `/alerts` | List / register webhook or Slack alert rule |
| `DELETE` | `/alerts/{id}` | Deactivate alert rule |
| `GET` | `/candidates/{hash}/status` | Pause state |
| `POST` | `/candidates/{hash}/pause` | Stop shadow traffic for this candidate |
| `POST` | `/candidates/{hash}/resume` | Resume shadow traffic |
| `POST` | `/export` | Export pairs to Braintrust or LangSmith |
| `GET` | `/health` | Service health |
| `GET` | `/metrics` | Prometheus metrics (text format) |

---

## Configuration reference

```python
ShadowConfig(
    # Required
    candidate_prompt="...",

    # Dispatch controls
    sample_rate=0.20,                    # fraction of production calls to shadow (default 1.0)
    daily_budget_usd=5.00,               # hard spend cap; resets at midnight UTC (default 10.0)
    rate_limit_rpm=60,                   # shadow uses 30% of this as its effective rate limit
    num_dispatcher_processes=1,          # N processes together respect these limits (budget + RPM
                                         # are divided by N so the aggregate stays within bounds)

    # Model comparison (optional)
    candidate_model="claude-opus-4-7",
    candidate_provider="anthropic",      # "openai" | "anthropic"

    # Multi-turn session (optional)
    session_id="user-session-abc",
    enable_incremental_replay=False,
    replay_divergence_threshold=0.80,    # replay trigger: BERTScore F1 < this

    # Infrastructure (falls back to Django settings / env vars)
    store_url="",                        # PostgreSQL URL
    kafka_bootstrap_servers="",
    kafka_topic="",

    # PII sanitization (optional)
    sanitize_fn=my_sanitizer,            # called on request payload before storage
)
```

---

## Test suite

```
426 tests, ~2 seconds, 9 skipped (ML model tests — transformers not installed in CI)
```

| File | Tests | Covers |
|---|---|---|
| `test_interceptor.py` | 19 | OpenAI/Anthropic wrappers, prompt substitution, stream tee |
| `test_dispatcher.py` | 79 | Kafka consumer, circuit breaker (incl. exponential backoff), budget guard, rate limiter, worker gate helpers, backpressure, frozen ShadowJob, module-level metrics |
| `test_comparison.py` | 71 | All 6 scorers, routing logic, pipeline orchestration, `__slots__`, error isolation, model singletons, warm-up, scoring claim lock |
| `test_api.py` | 25 | Core DRF endpoints, serializers, pagination, drift bucketing |
| `test_drift.py` | 32 | Drift view, per-bucket DB aggregation, time-window queries |
| `test_alerting.py` | 43 | Verdict change detection, webhook/Slack dispatch, JSONB aggregation, verdict helper isolation |
| `test_aliases.py` | 36 | Alias CRUD, hash resolution, 409 on duplicate, TTL cache hit/miss/expiry/invalidation |
| `test_significance.py` | 17 | Wilson CI, z-test, INSUFFICIENT_DATA boundary |
| `test_adapters.py` | 27 | LangChain/LlamaIndex callback adapter |
| `test_model_comparison.py` | 14 | Cross-model shadow comparison (same prompt, different model) |
| `test_deploy_decision.py` | 18 | Deployment decision API, readiness gate logic |
| `test_export.py` | 35 | Braintrust/LangSmith export, JSONL/CSV serialization |
| `test_replay.py` | 11 | Incremental multi-turn replay engine, divergence detection |
| `test_logging.py` | 6 | ContextVar injection, thread isolation, structured log field propagation |
| `test_health.py` | 2 | Health check endpoint |

---

## Known limitations

These are documented constraints, not bugs.

**Multi-turn context in Phase 1:** Shadow calls at turn N receive conversation history generated by the *production* prompt. Pairs are grouped by `session_id` + `turn_index`, but the production history is used as context. The incremental replay (opt-in, Phase 1.5) corrects this for diverged sessions.

**Shadow calls are never streamed:** Phase 1 shadow calls are always non-streaming. Streaming TTFT comparison is the highest-value next step for latency-sensitive chat UIs.

**Difference ≠ quality:** The comparison engine measures *what changed*, not *which response is better*. A shorter candidate that says the same thing will score lower on BERTScore Recall. Human review of the divergent pairs is always part of the workflow.

**PII in storage:** The store contains raw user messages. A `sanitize_fn` hook is available in `ShadowConfig`. The library emits a warning if no sanitizer is configured.

**Local ML models (~2.7 GB total):** BERTScore, NLI, and MiniCheck download their models on first use. `pipeline.warm_up()` moves this cost to startup rather than the first production pair.

---

## License

MIT © Devesh Singh
