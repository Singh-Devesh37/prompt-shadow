# CLAUDE.md — Prompt Shadow Testing Library

> **Project context file for AI-assisted development.** Read this before making any changes.
> **Source of truth for resolved decisions:** `TODO_DESIGN_DISCUSSIONS.md` supersedes this file where they conflict.

---

## Project Identity

- **Name:** Prompt Shadow Testing Library (`prompt-shadow`)
- **Author:** Devesh Singh
- **Type:** Python library (pip-installable) + Django REST API query service
- **One-liner:** Intercept production LLM calls, silently fire the same request with a candidate prompt, store both responses, score the differences — zero user impact, zero risk.
- **Analogy:** Netflix Diffy, but for LLM system prompts instead of HTTP services.

---

## Core Concept

**Shadow testing** is NOT A/B testing. The distinction is the entire value proposition:

| | A/B Testing | Shadow Testing |
|---|---|---|
| Who sees new prompt | Real users (split traffic) | Nobody (stored only) |
| Risk to users | Direct | Zero |
| When to use | After confidence | Before confidence |

Shadow testing is the **validation step before** A/B testing, not a replacement.

---

## Critical Invariant

**The user must NEVER wait for the shadow call.** The request flow is strict:

1. Interceptor captures the call
2. Primary call executes (production prompt) — synchronous, critical path
3. Response returned to user — **user experience ends here**
4. Shadow job published to Kafka (microsecond write, NOT the shadow call itself)
5. Dispatcher consumer fires shadow call asynchronously (user already has response)
6. Both responses stored as paired record
7. Comparison engine scores offline

Violating steps 1-3 (e.g., awaiting shadow before returning primary) defeats the entire purpose.

---

## Architecture — 5 Components

### 1. SDK Interceptor (`prompt_shadow/interceptor/`)
- Wraps OpenAI and Anthropic Python SDK clients at the method level
- `ShadowClient.chat.completions.create()` is interface-identical to the original
- Substitutes candidate prompt into system message, publishes `ShadowJob` to Kafka
- Streaming: tee-stream pattern — yields chunks to user while buffering for storage
- If `session_id` supplied: attaches to job for multi-turn session tracking
- Files: `openai_client.py`, `anthropic_client.py`, `prompt_substitution.py`, `stream_tee.py`

### 2. Shadow Dispatcher (`prompt_shadow/dispatcher/`)
- Kafka consumer group — at-least-once delivery semantics
- **Circuit breaker:** consecutive provider failures → temporary backoff per provider
- **Backpressure:** consumer lag exceeds threshold → dynamically increase sampling drop rate
- **Sampling:** stateless per-job `random() > sample_rate` check
- **Rate limiting:** token bucket per API provider (default: 30% of API rate limit)
- **Budget guard:** estimate cost before dispatch, halt at `daily_budget_usd`, reset midnight
- **DLQ:** failed jobs (after retries) published to dead letter Kafka topic for inspection
- **Graceful shutdown:** drain in-flight jobs on SIGTERM, commit Kafka offsets cleanly
- **Silent failure:** all exceptions caught, logged as warnings, never re-raised
- Files: `kafka_producer.py`, `kafka_consumer.py`, `worker.py`, `circuit_breaker.py`, `sampling.py`, `rate_limiter.py`, `budget.py`, `shadow_job.py`

### 3. Comparison Store (`prompt_shadow/store/`)
- PostgreSQL + JSONB via Django ORM + Django migrations
- Two tables: `shadow_pairs` (hot write path) and `comparison_scores` (offline scoring)
- Prompt versions tracked via SHA256 hash of prompt text
- Multi-turn tracking: `session_id` (TEXT, optional) + `turn_index` (INTEGER) on `shadow_pairs`
- Files: `models.py`, `repository.py`, `migrations/`

### 4. Comparison Engine (`prompt_shadow/comparison/`)
- Runs offline after both responses are stored. Full design in `COMPARISON_ENGINE_DESIGN.md`.
- **Adaptive tiered pipeline** — cheap checks always run, expensive only where needed:
  - **Tier 1 (all parallel, $0, every pair):** Structural scorer + BERTScore (DeBERTa-large) + NLI contradiction (DeBERTa-v3) + Cost delta
  - **Tier 2 ($0, ~15-25% of pairs):** MiniCheck factual consistency (770M local model), bidirectional
  - **Tier 3 ($0 local via Ollama, ~5-10% of pairs):** LLM-as-Judge, double-pass position bias mitigation
- **Routing:** hard flags (refusal mismatch, NLI contradiction > 0.8, format break) → Tier 3 direct. Soft flags (BERTScore F1 < 0.85, recall < 0.80, length anomaly) → Tier 2. 5% random sample → Tier 3.
- **Verdict:** SAFE / REVIEW_REQUIRED / UNSAFE with configurable thresholds
- All scorers implement `BaseScorer` → `score(pair: ShadowPair) → ScorerResult`
- Files: `pipeline.py`, `base_scorer.py`, `routing.py`, `scorers/structural.py`, `scorers/bertscore.py`, `scorers/nli.py`, `scorers/cost.py`, `scorers/minicheck.py`, `scorers/llm_judge.py`

### 5. Query API (`prompt_shadow/api/`)
- Django REST Framework endpoints for deploy decision-making
- `GET /summary?candidate_hash=` — SAFE/REVIEW_REQUIRED/UNSAFE verdict + aggregate metrics
- `GET /divergence?candidate_hash=&threshold=` — pairs below BERTScore threshold (human review list)
- `GET /cost-projection?candidate_hash=` — projected monthly cost delta
- `GET /pairs?candidate_hash=`, `GET /pairs/{id}` — paginated browsing and detail
- `GET /format-regressions?candidate_hash=` — structural check failures
- `GET /sessions/{session_id}/pairs` — multi-turn session view
- Files: `apps.py`, `serializers.py`, `urls.py`, `views/`

---

## Developer Integration — Two Lines

```python
from prompt_shadow import ShadowClient, ShadowConfig

config = ShadowConfig(
    candidate_prompt="You are a concise support agent. Answer in 2-3 sentences.",
    sample_rate=0.20,
    daily_budget_usd=5.00,
    store_url="postgresql://localhost/shadow_db",
    # Optional multi-turn:
    # enable_incremental_replay=True,
    # replay_divergence_threshold=0.80,
)

client = ShadowClient(primary_client=OpenAI(api_key=...), config=config)
# Use client.chat.completions.create() exactly like OpenAI client
```

---

## Tech Stack

| Layer | Choice |
|---|---|
| Language | Python |
| Async runtime | asyncio |
| Message queue | Kafka — durable shadow job queue, DLQ, consumer groups |
| Primary store | PostgreSQL + JSONB |
| ORM | Django ORM |
| Migrations | Django migrations |
| API framework | Django REST Framework (DRF) |
| API docs | drf-spectacular |
| Tier 1 scorer — semantic | BERTScore via `microsoft/deberta-large-mnli` (~800MB, local) |
| Tier 1 scorer — contradiction | NLI via `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (~400MB, local) |
| Tier 2 scorer | MiniCheck via `lytang/MiniCheck-Flan-T5-Large` (~1.5GB, local) |
| Tier 3 scorer | LLM-as-Judge via Ollama (local, $0) or OpenAI API |
| Rate limiting | Custom token bucket (~60 lines) |
| Observability | Prometheus metrics + structured logging |
| Packaging | pyproject.toml + hatchling → PyPI |
| Testing | pytest + pytest-asyncio, respx (mock API), httpx (test client) |
| Local env | Docker Compose — Postgres + Kafka + API service |

---

## File Structure

```
prompt-shadow/
├── pyproject.toml
├── README.md
├── docker-compose.yml           # Postgres + Kafka (KRaft mode) + API service
├── .env.example
├── manage.py
├── prompt_shadow_project/       # Django project settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── prompt_shadow/               # Installable library + Django app
│   ├── __init__.py              # Public exports: ShadowClient, ShadowConfig
│   ├── client.py                # ShadowClient
│   ├── config.py                # ShadowConfig dataclass
│   ├── interceptor/
│   │   ├── openai_client.py
│   │   ├── anthropic_client.py
│   │   ├── prompt_substitution.py
│   │   └── stream_tee.py
│   ├── dispatcher/
│   │   ├── kafka_producer.py    # Publishes ShadowJob to Kafka topic
│   │   ├── kafka_consumer.py    # Consumer group, at-least-once delivery
│   │   ├── worker.py            # Shadow call execution, error isolation
│   │   ├── circuit_breaker.py   # Per-provider circuit breaker
│   │   ├── sampling.py
│   │   ├── rate_limiter.py
│   │   ├── budget.py
│   │   └── shadow_job.py        # ShadowJob dataclass
│   ├── store/
│   │   ├── models.py            # Django ORM: ShadowPair, ComparisonScore
│   │   ├── repository.py
│   │   └── migrations/
│   ├── comparison/
│   │   ├── pipeline.py          # ComparisonPipeline orchestrator
│   │   ├── base_scorer.py       # BaseScorer ABC + ScorerResult dataclass
│   │   ├── routing.py           # Tier routing decision logic
│   │   └── scorers/
│   │       ├── structural.py    # Pure Python, <10ms
│   │       ├── bertscore.py     # DeBERTa-large, ~200ms
│   │       ├── nli.py           # DeBERTa-v3-NLI, sentence-level
│   │       ├── cost.py          # Arithmetic, <1ms
│   │       ├── minicheck.py     # Flan-T5-Large, bidirectional
│   │       └── llm_judge.py     # Ollama/API judge, double-pass
│   └── api/
│       ├── apps.py
│       ├── serializers.py       # DRF serializers
│       ├── urls.py
│       └── views/
│           ├── summary.py
│           ├── divergence.py
│           ├── cost_projection.py
│           ├── pairs.py
│           ├── sessions.py
│           └── format_regressions.py
└── tests/
    ├── conftest.py
    ├── test_interceptor.py
    ├── test_dispatcher.py
    ├── test_comparison.py
    └── test_api.py
```

---

## Phase 1 Build Plan (Weeks 1-5)

| Week | Target |
|---|---|
| 1 | Repo setup, pyproject.toml, Django project + ORM models + migrations, Docker Compose (Postgres + Kafka KRaft), health endpoint |
| 2 | OpenAI SDK wrapper, prompt substitution, stream tee, Kafka producer (shadow job publish) |
| 3 | Kafka consumer + dispatcher (sampling, rate limiter, budget guard, circuit breaker, DLQ, graceful shutdown). Anthropic wrapper. |
| 4 | Comparison engine — Tier 1 (structural, BERTScore, NLI, cost delta), Tier 2 (MiniCheck), Tier 3 (LLM-as-Judge). Store write path. |
| 5 | DRF query endpoints, Prometheus metrics, integration tests, README, PyPI publish |

**Done when:** `pip install prompt-shadow` → 2 code changes → run 24h → `GET /summary` → SAFE/REVIEW_REQUIRED/UNSAFE verdict with actionable pair list.

---

## Known Limitations (Documented, Not Bugs)

1. **Multi-turn context (Phase 1):** Shadow call at turn N receives conversation history generated by production prompt. Pairs are grouped by `session_id` + `turn_index` but no replay logic runs in Phase 1. Phase 1.5 (opt-in via `enable_incremental_replay=True`) adds incremental replay with divergence detection and prompt caching (50-80% token cost savings). Full session replay is Phase 3, deferred.

2. **Difference ≠ quality:** Comparison engine measures *what changed*, not *which is better*. Human reviews divergent pairs. Library identifies where to look.

3. **Streaming shadow calls:** Phase 1 shadow calls are always non-streaming. Shadow response buffered fully before storage. Streaming TTFT comparison is Phase 2.

4. **PII exposure:** Store contains raw user messages. Developer-supplied sanitization hook available. Library warns if no sanitizer configured.

---

## Scope Boundaries — What This Is NOT

- **Not a model comparison tool** — same model, different prompt only
- **Not a quality evaluator** — measures difference, not improvement
- **Not an A/B testing platform** — validates *before* user exposure
- **Not a full observability platform** — complementary to Langfuse/LangSmith
- **Not a replacement for synthetic evals** — complements PromptFoo/DeepEval

---

## Key Design Decisions

- **Kafka over in-process asyncio queue** — durable delivery, DLQ, consumer group management, no job loss on crash
- **Django ORM + DRF** — portfolio-driven; Django migrations replace Alembic, DRF replaces FastAPI
- **Two separate tables** (pairs vs scores) — hot write path isolated from offline scoring
- **Adaptive tiered comparison pipeline** — BERTScore + NLI always run ($0). MiniCheck on flagged pairs ($0). LLM-as-Judge on hard flags + 5% random (free locally via Ollama).
- **SHA256 prompt hashing** for version tracking (named aliases deferred to Phase 2)
- **Token bucket rate limiter** custom-built (~60 LOC) — no external dependency
- **Circuit breaker on dispatcher** — prevents cascade failures when provider is degraded
- **session_id + turn_index on shadow_pairs** — enables Phase 1.5 incremental replay

---

## DB Schema (Core Tables)

```sql
shadow_pairs: id(UUID), session_id(TEXT), turn_index(INTEGER),
              production_prompt_hash, candidate_prompt_hash,
              request_payload(JSONB), production_response(JSONB), shadow_response(JSONB),
              production_latency_ms, shadow_latency_ms,
              production_input_tokens, production_output_tokens,
              shadow_input_tokens, shadow_output_tokens,
              production_cost_usd, shadow_cost_usd, created_at

comparison_scores: pair_id(FK), scorer_name, score(0-1), metadata(JSONB), scored_at
```

---

## Comparison Engine Verdict Thresholds

| Metric | SAFE | UNSAFE | REVIEW_REQUIRED |
|---|---|---|---|
| NLI contradiction rate | < 2% | > 5% | between |
| Format regression rate | < 1% | > 5% | between |
| Refusal mismatch rate | < 1% | > 5% | between |
| Judge regression rate | < 3% (of judged) | > 10% | between |
| Avg BERTScore F1 | > 0.88 | — | < 0.88 |

---

## Future Phases

**Phase 1.5 (opt-in, in scope):** Incremental multi-turn replay with divergence detection. Uses provider prompt caching for 50-80% cost savings on shared prefix. Triggered when `session_id` present and BERTScore < 0.80. Controlled via `ShadowConfig.enable_incremental_replay`.

**Phase 2 (Months 2-3):** LangChain/LlamaIndex adapters, prompt version aliases, web dashboard, streaming TTFT metric, aggregate drift tracking, PoLL multi-judge panel

**Phase 3 (Months 4-6, if time permits):** Full multi-turn session replay with trained evaluator, statistical significance on aggregate scores, regression alerting, OTel integration, Braintrust/LangSmith export
