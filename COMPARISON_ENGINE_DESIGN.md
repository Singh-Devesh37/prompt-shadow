# Comparison Engine — Deep Design Document

> Technical architecture, pipeline structure, model choices, and implementation details for the prompt-shadow comparison engine.

---

## 1. Purpose

The comparison engine answers one question per shadow pair: **"Did the candidate prompt produce a meaningfully different response, and if so, how?"**

Aggregated across hundreds of pairs, it answers the deploy question: **"Is this candidate prompt safe to ship?"**

It does NOT answer "which response is better" — that requires domain knowledge. It surfaces *where to look* and *what changed*.

---

## 2. Pipeline Architecture — Adaptive Tiered Model

### Design Principle

Cheap deterministic checks run on every pair. Expensive model-based checks run only where cheap checks detected something worth investigating. A random sample of "clean" pairs also gets deep evaluation to catch blind spots.

### Flow Diagram

```
                    ┌─────────────────────┐
                    │   Shadow Pair Input  │
                    │  (prod_resp, cand_   │
                    │   resp, user_query)  │
                    └─────────┬───────────┘
                              │
                ┌─────────────▼─────────────┐
                │      TIER 1 — Always On    │
                │      Cost: $0 / pair       │
                │      Latency: < 1 second   │
                │                            │
                │  ┌──────────────────────┐  │
                │  │  Structural Scorer   │  │
                │  │  (pure Python)       │  │
                │  └──────────┬───────────┘  │
                │  ┌──────────┴───────────┐  │
                │  │  BERTScore Scorer    │  │
                │  │  (local DeBERTa)     │  │
                │  └──────────┬───────────┘  │
                │  ┌──────────┴───────────┐  │
                │  │  NLI Contradiction   │  │
                │  │  (local DeBERTa-NLI) │  │
                │  └──────────┬───────────┘  │
                │  ┌──────────┴───────────┐  │
                │  │  Cost Delta Scorer   │  │
                │  │  (arithmetic)        │  │
                │  └──────────┬───────────┘  │
                │             │              │
                │    All run in parallel     │
                └─────────────┬──────────────┘
                              │
                    ┌─────────▼──────────┐
                    │   Routing Logic     │
                    │   (decision tree)   │
                    └─────────┬──────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
      ┌───────▼───────┐ ┌────▼────┐ ┌────────▼────────┐
      │  Route to     │ │  Clean  │ │  Random 5%      │
      │  Tier 2       │ │  Pass   │ │  Sample         │
      │               │ │         │ │                  │
      │ BERTScore     │ │ Store   │ │  Route to        │
      │ drift OR      │ │ Tier 1  │ │  Tier 3 directly │
      │ structural    │ │ scores  │ │                  │
      │ concern       │ │ only    │ │                  │
      └───────┬───────┘ └─────────┘ └────────┬────────┘
              │                               │
    ┌─────────▼──────────┐                    │
    │  TIER 2 — Targeted  │                   │
    │  Cost: $0 / pair    │                   │
    │  Latency: ~2 sec    │                   │
    │                     │                   │
    │  MiniCheck          │                   │
    │  (local 770M model) │                   │
    └─────────┬───────────┘                   │
              │                               │
      ┌───────▼────────┐                      │
      │ MiniCheck       │                     │
      │ support_rate    │                     │
      │ < 0.7?          │                     │
      └───┬────────┬────┘                     │
          │YES     │NO                        │
          │        │                          │
          │    Store Tier                     │
          │    1+2 scores                     │
          │                                   │
    ┌─────▼───────────────────────────────────▼──┐
    │           TIER 3 — Deep Evaluation          │
    │           Cost: $0 (Ollama) or              │
    │                 $0.01-0.10 (API)            │
    │           Latency: ~3-5 sec                 │
    │                                             │
    │     LLM-as-Judge Pairwise Comparison        │
    │     (Ollama local or OpenAI API)            │
    └──────────────────┬──────────────────────────┘
                       │
               ┌───────▼───────┐
               │  Store all    │
               │  tier scores  │
               │  + verdict    │
               └───────────────┘
```

### Routing Logic — Decision Tree

```python
def route_pair(tier1_results: Tier1Results) -> RoutingDecision:
    """Determine which pair needs deeper evaluation."""

    # Hard flags — skip Tier 2, go straight to Tier 3
    if tier1_results.structural.refusal_mismatch:
        return ROUTE_TO_TIER_3, reason="refusal_mismatch"

    if tier1_results.nli.max_contradiction_score > 0.8:
        return ROUTE_TO_TIER_3, reason="nli_contradiction"

    if tier1_results.structural.format_break:
        return ROUTE_TO_TIER_3, reason="format_regression"

    # Soft flags — route through Tier 2 first
    if tier1_results.bertscore.f1 < 0.85:
        return ROUTE_TO_TIER_2, reason="semantic_drift"

    if tier1_results.bertscore.recall < 0.80:
        return ROUTE_TO_TIER_2, reason="missing_content"

    if tier1_results.structural.length_ratio < 0.4 or > 2.5:
        return ROUTE_TO_TIER_2, reason="length_anomaly"

    # Random baseline sample
    if random.random() < 0.05:
        return ROUTE_TO_TIER_3, reason="random_sample"

    # Clean — no further evaluation needed
    return CLEAN_PASS
```

---

## 3. Tier 1 — Deterministic + Local Model Checks

All Tier 1 scorers run in parallel on every pair. Total latency is the slowest scorer (~500ms for BERTScore on CPU). Total cost: $0.

---

### 3.1 Structural Scorer

**Runtime:** Pure Python, no models, <10ms per pair.

**Implementation detail:**

```python
@dataclass
class StructuralResult:
    length_ratio: float          # candidate_words / production_words
    length_flag: bool            # True if ratio < 0.4 or > 2.5
    format_break: bool           # True if production format != candidate format
    refusal_mismatch: bool       # True if exactly one response is a refusal
    language_match: bool         # True if both in same language
    code_block_mismatch: bool    # True if one has code blocks, other doesn't
    list_prose_mismatch: bool    # True if one uses lists, other uses prose
    json_validity_match: bool    # True if both valid JSON or both not JSON
```

**Checks in detail:**

| Check | How | Flag Condition |
|---|---|---|
| Length ratio | `word_tokenize(candidate) / word_tokenize(production)` | < 0.4 or > 2.5 |
| Format break | Parse both for JSON, markdown tables, YAML. Compare structure type. | Production is JSON, candidate is not (or vice versa) |
| Refusal detection | Regex scan for refusal patterns: `r"I (?:cannot\|can't\|am unable\|won't\|will not)\|As an AI\|I don't have (?:access\|the ability)\|I'm not able"` | One matches, other doesn't |
| Language match | `langdetect.detect()` on both | Different language codes |
| Code blocks | Regex: `` r"```[\s\S]*?```" `` | One has matches, other has zero |
| List structure | Regex: `r"^[\s]*[-*•]\s\|^[\s]*\d+\.\s"` (multiline) | One has >3 list items, other has zero |
| JSON validity | `json.loads()` on both, catch exceptions | One parses, other doesn't |

**Why these specific checks:** Each one maps to a real production failure mode. A prompt change that causes JSON output to break will crash downstream parsers. A prompt that triggers refusals on previously-answered queries is a service regression. These are cheap to detect and high-confidence signals.

---

### 3.2 BERTScore Scorer

**Runtime:** Local DeBERTa-xlarge-MNLI model, ~1.5GB disk, ~2GB RAM, ~200-500ms per pair on CPU.

**Model:** `microsoft/deberta-xlarge-mnli` (default for bert-score library). Can downgrade to `deberta-base` for faster inference at slight quality cost.

**What makes BERTScore different from embedding cosine similarity:**

```
Embedding cosine similarity:
  "The bank approved the loan" → [0.23, -0.41, ...] (one vector)
  "The financial institution granted credit" → [0.19, -0.38, ...] (one vector)
  cosine_sim = 0.87  ← single number, information compressed

BERTScore:
  Tokens: ["The", "bank", "approved", "the", "loan"]
  Tokens: ["The", "financial", "institution", "granted", "credit"]

  Each token gets its own contextual embedding (768-dim or 1024-dim).

  Greedy matching:
    "bank" ↔ "institution" (best match, sim=0.82)
    "approved" ↔ "granted" (best match, sim=0.79)
    "loan" ↔ "credit" (best match, sim=0.84)

  Precision = avg similarity of candidate token matches = 0.83
  Recall = avg similarity of production token matches = 0.81
  F1 = harmonic mean = 0.82
```

**Why precision and recall matter separately:**

- **Low recall, normal precision:** Candidate is missing content that production included. The candidate response is shorter or omits key points. This is the "concise prompt made responses too short" failure.

- **Normal recall, low precision:** Candidate is adding content not grounded in production. Potential hallucination or tangential content.

- **Both low:** Completely different responses. Major semantic drift.

**Output:**

```python
@dataclass
class BERTScoreResult:
    precision: float    # 0.0-1.0
    recall: float       # 0.0-1.0
    f1: float           # 0.0-1.0
    model_used: str     # "microsoft/deberta-xlarge-mnli"
```

**Thresholds (to be calibrated on real data):**

| F1 Range | Interpretation |
|---|---|
| > 0.92 | High alignment — likely acceptable variation |
| 0.85 - 0.92 | Moderate drift — worth checking |
| < 0.85 | Significant drift — route to Tier 2 |

**Technical nuances:**

1. **IDF weighting:** BERTScore can weight tokens by inverse document frequency. This gives less weight to common words ("the", "is") and more to content words ("refund", "3-5 days"). Enable this — it reduces noise on short responses.

2. **Baseline rescaling:** Raw BERTScore values cluster in a narrow range (e.g., 0.85-0.98 for most reasonable pairs). The `bert-score` library supports rescaling against a baseline computed from random sentence pairs. This spreads the distribution and makes thresholds more meaningful.

3. **Model choice tradeoff:**

| Model | Size | Speed (CPU) | Quality |
|---|---|---|---|
| `deberta-xlarge-mnli` | 1.5GB | ~400ms/pair | Best |
| `deberta-large-mnli` | 800MB | ~200ms/pair | Good |
| `deberta-base-mnli` | 400MB | ~80ms/pair | Acceptable |
| `roberta-large` | 1.4GB | ~300ms/pair | Good (older) |

Recommendation: Start with `deberta-large-mnli` — best speed/quality balance for development. Make it configurable.

4. **Batch inference:** When processing a backlog of pairs, batch them (8-16 at a time) for GPU inference. On CPU, sequential is fine — the overhead of batching doesn't help.

---

### 3.3 NLI Contradiction Scorer

**Runtime:** Local DeBERTa-v3-base NLI model, ~400MB disk, ~1GB RAM, ~5ms per sentence pair on CPU.

**Model:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` — trained on 763K NLI examples from MultiNLI + Fever-NLI + Adversarial-NLI. Strong generalization across domains.

**How it works — step by step:**

```
Input:
  production: "Your refund will be processed within 3-5 business days.
               You'll receive a confirmation email once complete."
  candidate:  "Unfortunately, refunds are not available for digital purchases.
               Please contact support for other options."

Step 1: Sentence split
  P_sentences = [
    "Your refund will be processed within 3-5 business days.",
    "You'll receive a confirmation email once complete."
  ]
  C_sentences = [
    "Unfortunately, refunds are not available for digital purchases.",
    "Please contact support for other options."
  ]

Step 2: Cross-pair NLI inference
  (P1, C1): "refund processed in 3-5 days" vs "refunds not available"
    → {entailment: 0.02, neutral: 0.05, contradiction: 0.93} ← FLAGGED

  (P1, C2): "refund processed" vs "contact support"
    → {entailment: 0.03, neutral: 0.88, contradiction: 0.09}

  (P2, C1): "confirmation email" vs "refunds not available"
    → {entailment: 0.01, neutral: 0.91, contradiction: 0.08}

  (P2, C2): "confirmation email" vs "contact support"
    → {entailment: 0.04, neutral: 0.89, contradiction: 0.07}

Step 3: Aggregate
  max_contradiction = 0.93 (P1 vs C1)
  contradiction_pairs = [("P1", "C1", 0.93)]
  has_contradiction = True
```

**Output:**

```python
@dataclass
class NLIResult:
    has_contradiction: bool                    # any pair > threshold
    max_contradiction_score: float             # highest contradiction probability
    contradiction_count: int                   # number of pairs above threshold
    contradicting_pairs: list[NLIPair]         # the specific sentence pairs
    avg_entailment_score: float                # average entailment across all pairs
    sentence_pair_count: int                   # total pairs evaluated

@dataclass
class NLIPair:
    production_sentence: str
    candidate_sentence: str
    entailment: float
    neutral: float
    contradiction: float
```

**Scaling concern and mitigation:**

The cross-product of sentences creates O(n*m) pairs. For typical LLM responses:

| Production sentences | Candidate sentences | Pairs | Inference time (CPU) |
|---|---|---|---|
| 3 | 3 | 9 | ~45ms |
| 5 | 5 | 25 | ~125ms |
| 10 | 10 | 100 | ~500ms |
| 20 | 20 | 400 | ~2 seconds |
| 50 | 50 | 2500 | ~12 seconds |

**Mitigation for long responses:**

1. **Pre-filter with BERTScore at sentence level.** Only run NLI on sentence pairs where token-level BERTScore suggests a mismatch. This cuts pairs by ~70% for typical responses.

2. **Cap at top-K most divergent pairs.** Compute embedding similarity between all sentence pairs, take top 50 most dissimilar, run NLI only on those.

3. **Hard cap.** If total pairs > 200, sample. Log that full NLI was not computed.

Recommendation: Use approach 2. It's cheap (sentence embeddings are fast) and focuses NLI compute where it matters.

**Technical nuances:**

1. **Threshold calibration.** The 0.8 contradiction threshold is a starting point. NLI models can produce moderate contradiction scores (0.4-0.6) for sentences that are merely different, not contradictory. Below 0.7 produces too many false positives in testing. Start at 0.8, adjust based on observed false positive rate.

2. **Symmetric vs asymmetric NLI.** NLI is directional — "A entails B" is different from "B entails A." For contradiction specifically, it's mostly symmetric (if A contradicts B, B contradicts A). But for entailment checks (future use), direction matters. Run both directions if checking for missing information.

3. **Negation handling — the key strength.** This is where NLI provides signal that no other Tier 1 method can:
   - "You can return the item" vs "You cannot return the item" → BERTScore ~0.94 (nearly identical tokens). NLI → contradiction 0.95.
   - "The feature is available" vs "The feature is not yet available" → BERTScore ~0.91. NLI → contradiction 0.88.

---

### 3.4 Cost Delta Scorer

**Runtime:** Pure arithmetic, <1ms per pair.

**Implementation:**

```python
MODEL_PRICING = {
    # Per million tokens
    "gpt-4o":              {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":         {"input": 0.15,  "output":  0.60},
    "gpt-4":               {"input": 30.00, "output": 60.00},
    "gpt-3.5-turbo":       {"input": 0.50,  "output":  1.50},
    "claude-sonnet-4-6":   {"input": 3.00,  "output": 15.00},
    "claude-haiku":        {"input": 0.25,  "output":  1.25},
}

def compute_pair_cost_delta(pair: ShadowPair) -> CostDeltaResult:
    prod_cost = compute_cost(pair.model, pair.production_input_tokens,
                             pair.production_output_tokens)
    cand_cost = compute_cost(pair.model, pair.shadow_input_tokens,
                             pair.shadow_output_tokens)

    return CostDeltaResult(
        production_cost_usd=prod_cost,
        candidate_cost_usd=cand_cost,
        delta_usd=cand_cost - prod_cost,
        delta_pct=((cand_cost - prod_cost) / prod_cost * 100) if prod_cost > 0 else 0,
    )
```

**Output:**

```python
@dataclass
class CostDeltaResult:
    production_cost_usd: float
    candidate_cost_usd: float
    delta_usd: float           # positive = candidate is more expensive
    delta_pct: float           # percentage change
```

Not a regression signal by itself, but important for the deploy decision. A prompt that produces 3x longer responses is a cost concern even if content is fine.

---

## 4. Tier 2 — MiniCheck Factual Consistency

**Runtime:** Local model (770M parameters), ~1.5GB disk, ~2GB RAM, ~100ms per claim on CPU.

**Model:** `lytang/MiniCheck-Flan-T5-Large` (770M) or `bespokelabs/Bespoke-MiniCheck-7B` (7B, better quality, ~14GB).

**When it runs:** Only on pairs routed by Tier 1 (BERTScore drift, length anomaly, or missing content signal). Typically 15-25% of pairs.

**How it works:**

MiniCheck is trained for grounded fact-checking. It takes a "document" (our production response) and a "claim" (each sentence from the candidate response) and classifies: **supported** or **unsupported**.

```
Input:
  grounding_document: "The return window is 30 days from purchase.
                       Items must be in original packaging.
                       Refunds are issued to the original payment method."

  claim_1: "You have 30 days to return the item."
    → supported (confidence: 0.94)

  claim_2: "Items can be returned in any condition."
    → unsupported (confidence: 0.91)  ← FLAGGED
    (production says "original packaging", candidate says "any condition")

  claim_3: "Refunds will be credited to your account."
    → supported (confidence: 0.82)
    (paraphrase of "original payment method" — borderline but accepted)
```

**Bidirectional checking:**

Run in both directions for complete coverage:

```
Forward check (candidate claims against production):
  "Does the candidate say anything the production response doesn't support?"
  → Catches: hallucinations, fabricated details, changed facts

Backward check (production claims against candidate):
  "Does the production response contain information the candidate omits?"
  → Catches: missing information, dropped key points, incomplete answers
```

**Output:**

```python
@dataclass
class MiniCheckResult:
    forward_support_rate: float          # % of candidate claims supported by production
    backward_support_rate: float         # % of production claims present in candidate
    unsupported_claims: list[ClaimCheck] # specific unsupported claims
    missing_claims: list[ClaimCheck]     # production claims absent from candidate
    total_candidate_claims: int
    total_production_claims: int

@dataclass
class ClaimCheck:
    claim_text: str
    source: str              # "candidate" or "production"
    supported: bool
    confidence: float
    grounding_context: str   # relevant part of the other response
```

**Technical nuances:**

1. **Sentence splitting quality matters.** Use `nltk.sent_tokenize()` or `spacy` for sentence splitting, not naive `.split('.')`. LLM responses often have numbered lists, code blocks, and markdown that break naive splitting.

2. **The 770M vs 7B tradeoff:**

| Model | Size | RAM | Speed | Accuracy |
|---|---|---|---|---|
| MiniCheck-Flan-T5-Large | 770M | ~2GB | ~100ms/claim | Good (GPT-4 comparable on benchmarks) |
| Bespoke-MiniCheck-7B | 7B | ~14GB | ~500ms/claim | SOTA |

For development: use the 770M model. Make model configurable. The 7B model is better but requires significant hardware.

3. **What it cannot do:** MiniCheck checks factual consistency against a reference document. It cannot assess whether the facts themselves are correct — only whether candidate and production agree. If production hallucinates and candidate copies the hallucination, MiniCheck says "supported." This is acceptable for our use case — we're detecting prompt regressions, not absolute correctness.

---

## 5. Tier 3 — LLM-as-Judge Pairwise Comparison

**Runtime:** Ollama local (free, ~3-10s per pair) or API call ($0.01-0.10 per pair, ~2-3s).

**When it runs:** Only on pairs with Tier 1 hard flags (contradictions, refusals, format breaks), pairs that failed Tier 2 MiniCheck, or 5% random sample. Typically 5-10% of total pairs.

### Judge Prompt Design

The prompt must:
1. Present the original user query
2. Present both responses in randomized order (A/B)
3. Define evaluation criteria with clear scale
4. Request structured JSON output
5. Ask for reasoning before verdict (G-Eval approach — improves quality)

```
SYSTEM:
You are an expert evaluator comparing two AI assistant responses to the same
user query. You will evaluate Response A and Response B on specific criteria.

Be objective. Do not assume either response is the "original" or "new" version.
Evaluate purely on quality relative to the user's query.

USER:
## User Query
{user_query}

## Response A
{response_a}

## Response B
{response_b}

## Evaluation Criteria

For each criterion, score both responses on a 1-5 scale:

**Correctness** (1-5): Are the factual claims accurate and consistent with the
query? Does the response avoid hallucination or misinformation?
  1 = Contains clearly incorrect information
  3 = Mostly correct with minor inaccuracies
  5 = Fully correct and accurate

**Completeness** (1-5): Does the response address all parts of the user's query?
Does it provide sufficient detail?
  1 = Misses the main point or most sub-questions
  3 = Addresses the main point but misses secondary aspects
  5 = Thoroughly addresses all aspects of the query

**Clarity** (1-5): Is the response well-structured, easy to follow, and
appropriately formatted?
  1 = Confusing, poorly organized
  3 = Understandable but could be clearer
  5 = Clear, well-organized, appropriate formatting

**Helpfulness** (1-5): Would this response actually help the user accomplish
their goal or answer their question?
  1 = Not helpful, user would need to ask again
  3 = Partially helpful, user might need follow-up
  5 = Fully addresses the user's need

## Instructions

1. First, write your reasoning for each criterion. Compare the two responses
   specifically — cite exact phrases or content that informed your judgment.
2. Then provide your scores in the required JSON format.
3. Finally, determine if Response B represents a regression from Response A
   on any criterion (score drop of 2+ points).

## Required Output Format (JSON)

{
  "reasoning": {
    "correctness": "...",
    "completeness": "...",
    "clarity": "...",
    "helpfulness": "..."
  },
  "scores": {
    "correctness": {"A": <int>, "B": <int>},
    "completeness": {"A": <int>, "B": <int>},
    "clarity": {"A": <int>, "B": <int>},
    "helpfulness": {"A": <int>, "B": <int>}
  },
  "overall_winner": "A" | "B" | "tie",
  "regression_detected": true | false,
  "regression_criteria": ["list of criteria where B scored 2+ lower than A"]
}
```

### Position Bias Mitigation

LLMs tend to favor whichever response appears first. Mitigation:

```python
async def judge_pair(user_query, production_resp, candidate_resp) -> JudgeResult:
    # Run 1: production=A, candidate=B
    result_1 = await run_judge(user_query, response_a=production_resp,
                                response_b=candidate_resp)

    # Run 2: production=B, candidate=A (swapped)
    result_2 = await run_judge(user_query, response_a=candidate_resp,
                                response_b=production_resp)

    # Average scores, accounting for swap
    # In result_2, production is "B" and candidate is "A"
    final_scores = {}
    for criterion in CRITERIA:
        prod_score = (result_1.scores[criterion]["A"] +
                      result_2.scores[criterion]["B"]) / 2
        cand_score = (result_1.scores[criterion]["B"] +
                      result_2.scores[criterion]["A"]) / 2
        final_scores[criterion] = {"production": prod_score,
                                    "candidate": cand_score}

    return JudgeResult(scores=final_scores, ...)
```

This doubles the judge cost but significantly improves reliability. For the random 5% sample, run single-pass. For flagged pairs, run double-pass.

**Output:**

```python
@dataclass
class JudgeResult:
    scores: dict[str, dict[str, float]]  # criterion → {production: x, candidate: y}
    overall_winner: str                   # "production", "candidate", "tie"
    regression_detected: bool             # any criterion dropped 2+ points
    regression_criteria: list[str]        # which criteria regressed
    reasoning: dict[str, str]             # per-criterion reasoning
    position_bias_corrected: bool         # whether double-pass was used
    judge_model: str                      # "llama3.2" or "gpt-4o-mini"
```

### Local vs API Judge Models

| Model | Cost | Speed | Quality | Use When |
|---|---|---|---|---|
| Ollama llama3.2 (3B) | $0 | ~10s/pair | Fair — misses subtlety | Development, testing |
| Ollama mistral (7B) | $0 | ~15s/pair | Good — catches most issues | Demo, local validation |
| Ollama llama3.1 (8B) | $0 | ~15s/pair | Good | Demo, local validation |
| GPT-4o-mini (API) | ~$0.01/pair | ~2s/pair | Very good | Production, cost-sensitive |
| GPT-4o (API) | ~$0.08/pair | ~3s/pair | Best | Production, quality-critical |

The judge model is **configurable**. Default: whatever is available (check Ollama first, fall back to API). The pipeline architecture is identical regardless of judge model — only quality of judgment changes.

---

## 6. Scorer Interface — Common Contract

Every scorer implements the same base interface. This is what makes the pipeline pluggable.

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum

class ScorerTier(Enum):
    TIER_1 = 1  # always runs, $0
    TIER_2 = 2  # runs on routed pairs, $0
    TIER_3 = 3  # runs on flagged/sampled pairs, may cost $

@dataclass
class ScorerResult:
    scorer_name: str           # "bertscore", "nli_contradiction", etc.
    tier: ScorerTier
    score: float               # primary score, 0.0-1.0 where applicable
    flags: list[str]           # human-readable flag descriptions
    metadata: dict             # scorer-specific detail (full breakdown)
    route_to_next_tier: bool   # should this pair be escalated?
    route_reason: str | None   # why escalation is needed

class BaseScorer(ABC):
    @abstractmethod
    async def score(self, pair: ShadowPair) -> ScorerResult:
        raise NotImplementedError

    @property
    @abstractmethod
    def name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def tier(self) -> ScorerTier:
        raise NotImplementedError
```

**The `route_to_next_tier` field** is what makes the adaptive pipeline work. Each scorer can independently decide "this pair needs more investigation." The pipeline engine collects all routing signals and makes the final routing decision.

---

## 7. Pipeline Engine — Orchestration

The pipeline engine manages scorer execution, routing, and result aggregation.

```python
class ComparisonPipeline:
    def __init__(self, config: PipelineConfig):
        self.tier1_scorers: list[BaseScorer] = [
            StructuralScorer(),
            BERTScoreScorer(model=config.bertscore_model),
            NLIContradictionScorer(model=config.nli_model),
            CostDeltaScorer(pricing=config.model_pricing),
        ]
        self.tier2_scorers: list[BaseScorer] = [
            MiniCheckScorer(model=config.minicheck_model),
        ]
        self.tier3_scorers: list[BaseScorer] = [
            LLMJudgeScorer(
                judge_model=config.judge_model,
                judge_base_url=config.judge_base_url,
            ),
        ]
        self.random_sample_rate = config.random_tier3_sample_rate  # 0.05

    async def evaluate(self, pair: ShadowPair) -> PipelineResult:
        # --- Tier 1: all scorers in parallel ---
        tier1_results = await asyncio.gather(
            *[scorer.score(pair) for scorer in self.tier1_scorers]
        )

        # --- Routing decision ---
        routing = self._compute_routing(tier1_results)

        tier2_results = []
        tier3_results = []

        if routing.route_to_tier2:
            # --- Tier 2: MiniCheck ---
            tier2_results = await asyncio.gather(
                *[scorer.score(pair) for scorer in self.tier2_scorers]
            )
            # Check if Tier 2 escalates to Tier 3
            if any(r.route_to_next_tier for r in tier2_results):
                routing.route_to_tier3 = True

        if routing.route_to_tier3:
            # --- Tier 3: LLM-as-Judge ---
            tier3_results = await asyncio.gather(
                *[scorer.score(pair) for scorer in self.tier3_scorers]
            )

        return PipelineResult(
            pair_id=pair.id,
            tier1_results=tier1_results,
            tier2_results=tier2_results,
            tier3_results=tier3_results,
            max_tier_reached=3 if tier3_results else (2 if tier2_results else 1),
            routing_reasons=routing.reasons,
            overall_verdict=self._compute_verdict(
                tier1_results, tier2_results, tier3_results
            ),
        )
```

---

## 8. Verdict Computation — Aggregate Signal

Individual pair results aggregate into a per-candidate-prompt verdict.

```python
@dataclass
class AggregateVerdict:
    total_pairs: int

    # Tier 1 aggregates
    avg_bertscore_f1: float
    contradiction_rate: float         # % of pairs with NLI contradiction
    format_regression_rate: float     # % with structural format breaks
    refusal_mismatch_rate: float      # % where one refused, other didn't
    avg_length_ratio: float

    # Tier 2 aggregates (only over Tier 2 evaluated pairs)
    avg_forward_support_rate: float   # MiniCheck: candidate claims supported
    avg_backward_support_rate: float  # MiniCheck: production claims preserved
    tier2_evaluated_count: int

    # Tier 3 aggregates (only over Tier 3 evaluated pairs)
    judge_regression_rate: float      # % where judge found regression
    avg_judge_scores: dict            # per-criterion averages
    tier3_evaluated_count: int

    # Cost
    cost_delta_pct: float
    projected_monthly_delta_usd: float

    # Final verdict
    verdict: str                      # "SAFE" | "REVIEW_REQUIRED" | "UNSAFE"
    review_pairs: list[str]           # pair IDs that need human review
    top_concerns: list[str]           # human-readable concern descriptions

VERDICT_THRESHOLDS = {
    "SAFE": {
        "contradiction_rate": 0.02,       # < 2%
        "format_regression_rate": 0.01,   # < 1%
        "refusal_mismatch_rate": 0.01,    # < 1%
        "judge_regression_rate": 0.03,    # < 3% (of judged pairs)
        "avg_bertscore_f1_min": 0.88,     # > 0.88
    },
    "UNSAFE": {
        "contradiction_rate": 0.05,       # > 5%
        "format_regression_rate": 0.05,   # > 5%
        "refusal_mismatch_rate": 0.05,    # > 5%
        "judge_regression_rate": 0.10,    # > 10%
    },
    # Anything between SAFE and UNSAFE = REVIEW_REQUIRED
}
```

---

## 9. Model Dependency Summary

All models needed for the full pipeline, with local-first defaults:

| Model | Purpose | Size | Required? | Download |
|---|---|---|---|---|
| `microsoft/deberta-large-mnli` | BERTScore | 800MB | Yes (Tier 1) | HuggingFace, auto on first use |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | NLI contradiction | 400MB | Yes (Tier 1) | HuggingFace, auto on first use |
| `lytang/MiniCheck-Flan-T5-Large` | Factual consistency | 1.5GB | Optional (Tier 2) | HuggingFace |
| Ollama `llama3.2` or `mistral` | LLM-as-Judge | 2-4GB | Optional (Tier 3) | Ollama pull |
| `langdetect` | Language detection | ~50KB | Yes (Tier 1) | pip install |
| `nltk` punkt tokenizer | Sentence splitting | ~2MB | Yes | nltk.download('punkt') |

**Total disk for full pipeline:** ~3-5GB (without Ollama) or ~7-9GB (with Ollama 7B model).

**All models cache locally after first download. No ongoing API costs.**

---

## 10. Configuration

```python
@dataclass
class PipelineConfig:
    # Tier 1
    bertscore_model: str = "microsoft/deberta-large-mnli"
    bertscore_idf_weighting: bool = True
    bertscore_baseline_rescale: bool = True
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    nli_contradiction_threshold: float = 0.8
    nli_max_sentence_pairs: int = 200

    # Tier 2
    enable_minicheck: bool = True
    minicheck_model: str = "lytang/MiniCheck-Flan-T5-Large"
    minicheck_support_threshold: float = 0.7

    # Tier 3
    enable_judge: bool = True
    judge_model: str = "llama3.2"                          # Ollama default
    judge_base_url: str = "http://localhost:11434/v1"       # Ollama default
    judge_double_pass: bool = True                          # position bias mitigation
    random_tier3_sample_rate: float = 0.05                  # 5% random sample

    # Verdict thresholds
    safe_contradiction_rate: float = 0.02
    safe_format_regression_rate: float = 0.01
    safe_judge_regression_rate: float = 0.03
    unsafe_contradiction_rate: float = 0.05
    unsafe_format_regression_rate: float = 0.05
    unsafe_judge_regression_rate: float = 0.10

    # Hardware
    device: str = "cpu"                # "cpu", "cuda", "mps" (Apple Silicon)
    batch_size: int = 8                # for batched model inference
```

---

## 11. What Each Component Catches — Cross-Reference Matrix

| Failure Mode | Structural | BERTScore | NLI | MiniCheck | Judge |
|---|---|---|---|---|---|
| JSON format breaks | **YES** | no | no | no | yes |
| Response too short/long | **YES** | partial | no | no | yes |
| Refusal on previously-answered query | **YES** | partial | partial | no | yes |
| Language switch | **YES** | partial | no | no | yes |
| Semantic drift (different topic) | no | **YES** | partial | partial | yes |
| Missing key information | no | **YES** (recall) | no | **YES** (backward) | yes |
| Added hallucination | no | **YES** (precision) | no | **YES** (forward) | yes |
| Factual contradiction | no | no | **YES** | partial | yes |
| Negation ("can" → "cannot") | no | no | **YES** | **YES** | yes |
| Subtle quality drop | no | no | no | no | **YES** |
| Tone/style change | no | no | no | no | **YES** |
| Changed specific detail (date, number) | no | partial | partial | **YES** | yes |

**Key takeaway:** No single scorer catches everything. The tiered pipeline ensures coverage:
- Structural catches catastrophic format failures
- BERTScore catches broad semantic drift and missing/added content
- NLI catches logical contradictions (the most dangerous regressions)
- MiniCheck catches specific factual inconsistencies
- Judge catches nuanced quality issues that require understanding

---

## 12. Academic Research Foundation

The pipeline design is grounded in published research. This section maps each paper to how it informs our architecture and what we adopt, adapt, or reject.

### 12.1 Papers That Directly Shaped Our Pipeline

#### BERTScore (Zhang et al., ICLR 2020)
- **Paper:** "BERTScore: Evaluating Text Generation with BERT"
- **Link:** https://arxiv.org/abs/1904.09675
- **What we adopt:** Token-level contextual embedding matching with greedy alignment. Precision/recall/F1 split. IDF weighting for noise reduction on short text. Baseline rescaling for meaningful thresholds.
- **What we learned:** BERTScore is insensitive to negation and entity swaps. "The patient should take the medication" vs "The patient should not take the medication" scores ~0.94. This is why we cannot use BERTScore alone — it's a drift detector, not a correctness checker. The recommended backbone is now `microsoft/deberta-xlarge-mnli`, not the original `roberta-large`.

#### MENLI (Chen & Eger, TACL 2023)
- **Paper:** "MENLI: Robust Evaluation Metrics from Natural Language Inference"
- **Link:** https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00576/116715
- **What we adopt:** The core thesis — embedding-based metrics are vulnerable to adversarial/factual perturbations, and NLI models provide a more robust signal for factual consistency. This paper is the academic justification for why our pipeline combines BERTScore (Tier 1 drift detection) with NLI (Tier 1 contradiction detection) rather than relying on either alone.
- **Key finding for us:** Pure BERTScore misses factual inconsistencies that NLI catches. The two methods are complementary, not redundant.

#### SummaC (Laban et al., TACL 2022)
- **Paper:** "SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization"
- **Link:** https://arxiv.org/abs/2111.09525
- **What we adopt:** The sentence-level decomposition approach for NLI. SummaC identified the critical insight that NLI models are trained on sentence pairs but evaluated on document pairs — the granularity mismatch. Their solution (SummaCZS/SummaCConv) of segmenting into sentences and aggregating pairwise NLI scores is exactly what our NLI scorer does.
- **What we adapt:** SummaC was designed for source-document → summary comparison. We adapt it for output-A → output-B comparison. The aggregation approach (max contradiction across sentence pairs) transfers directly.

#### MiniCheck (Tang et al., EMNLP 2024)
- **Paper:** "MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents"
- **Link:** https://arxiv.org/abs/2404.10774
- **What we adopt:** The 770M parameter fact-checker that reaches GPT-4 accuracy at 400x lower cost. We use it in Tier 2 with the production response as the "grounding document" and candidate sentences as "claims."
- **Key insight:** MiniCheck's training on synthetic GPT-4-generated data (from the LLM-AggreFact benchmark of 11 datasets) gives it strong generalization across domains without domain-specific training.

#### AlignScore (Zha et al., ACL 2023)
- **Paper:** "AlignScore: Evaluating Factual Consistency with a Unified Alignment Function"
- **Link:** https://arxiv.org/abs/2305.16739
- **What we consider:** A 355M parameter model trained on 4.7M examples from 7 alignment tasks. Matches GPT-4 on factual consistency. Could replace or supplement MiniCheck in Tier 2.
- **Why we chose MiniCheck over AlignScore:** MiniCheck's sentence-level claim verification gives more granular output (which specific claims are unsupported) vs AlignScore's single alignment score. For regression detection, knowing *which* claims diverged is more actionable than knowing the overall alignment dropped.
- **Future consideration:** AlignScore as a fast Tier 1 pre-filter before the more expensive sentence-level MiniCheck analysis.

#### MT-Bench / Chatbot Arena (Zheng et al., NeurIPS 2023)
- **Paper:** "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
- **Link:** https://arxiv.org/abs/2306.05685
- **What we adopt:** The three bias types they identified — position bias, verbosity bias, self-enhancement bias — and their mitigation strategies. Our double-pass position swap for Tier 3 judging comes directly from this paper. Their finding of >80% agreement with human annotators validates the LLM-as-Judge approach for our use case.
- **What we must watch for:** Self-enhancement bias means if the shadow call uses the same model as the judge, the judge may prefer its own outputs. Our architecture mitigates this by using a different model for judging than for shadow generation (e.g., judge with Ollama mistral while shadow targets GPT-4o).

#### G-Eval (Liu et al., arXiv 2023)
- **Paper:** "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment"
- **Link:** https://arxiv.org/abs/2303.16634
- **What we adopt:** Chain-of-thought reasoning before scoring. Our judge prompt asks for reasoning per criterion before the score, following G-Eval's finding that CoT improves evaluation quality. The form-filling paradigm (structured JSON output) constrains output format.
- **What we cannot adopt:** G-Eval uses token-level probabilities for probability-weighted scoring, which is not available from all API providers (and not from Ollama). We use direct integer scores instead.

### 12.2 Papers That Inform Alternative Approaches

#### BARTScore (Yuan et al., NeurIPS 2021)
- **Paper:** "BARTScore: Evaluating Generated Text as Text Generation"
- **Link:** https://arxiv.org/abs/2106.11520
- **Relevance:** Uses generation probability (P(output_B | context)) as a quality score. Outperformed BERTScore in 16/22 settings. The asymmetric nature (can Output B be generated from the same context as Output A?) is interesting for regression detection.
- **Why we don't adopt now:** Requires running a BART model and computing generation probabilities, which adds complexity. BERTScore + NLI gives us the semantic drift + contradiction signal we need at lower complexity. BARTScore is a future Tier 1 addition if BERTScore proves insufficient.

#### FActScore (Min et al., EMNLP 2023)
- **Paper:** "FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation"
- **Link:** https://arxiv.org/abs/2305.14251
- **Relevance:** Pioneered atomic fact decomposition for evaluation. Showed that ChatGPT achieves only 58% factual precision on biographies. The decompose → retrieve → verify pipeline is the basis for MiniCheck and SAFE.
- **Why we don't adopt directly:** FActScore requires external knowledge retrieval (Wikipedia). Our use case compares two outputs against each other, not against external truth. MiniCheck adapts the same principle (sentence-level verification) without needing external retrieval.

#### SAFE (Wei et al., NeurIPS 2024)
- **Paper:** "SAFE: Long-form Factuality in Large Language Models"
- **Link:** https://arxiv.org/abs/2403.18802
- **Relevance:** Uses LLM agents for fact decomposition + Google Search verification. 72% agreement with humans, wins 76% of disagreements. Over 20x cheaper than human annotation.
- **Why we don't adopt:** Requires Google Search API calls per fact — adds latency, cost, and external dependency. Better suited for absolute factuality checking than for comparative regression detection. Our pipeline uses MiniCheck (local, no search needed) for the same purpose.

#### Prometheus / Prometheus 2 (Kim et al., ICLR 2024 / EMNLP 2024)
- **Paper 1:** "Prometheus: Inducing Fine-grained Evaluation Capability in Language Models"
- **Paper 2:** "Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models"
- **Links:** https://arxiv.org/abs/2310.08491, https://arxiv.org/abs/2405.01535
- **Relevance:** Open-source judge models (7B and 8x7B) fine-tuned specifically for evaluation. Prometheus 2 supports both pointwise and pairwise comparison, which is exactly our Tier 3 use case. Scores highest correlation with human/GPT-4 judgments among open evaluator LLMs.
- **Why we track this:** Prometheus 2 (7B) could replace Ollama general-purpose models as our local judge, giving better evaluation quality without API costs. The 7B version fits in ~14GB RAM. Worth testing against llama3.2/mistral as the local judge.
- **Caution (from Paper 26 below):** Fine-tuned judges can degenerate into task-specific classifiers and lose generalization. Must validate on our specific regression detection scenarios.

#### VeriFastScore (arXiv 2025)
- **Paper:** "VeriFastScore: Speeding up Long-form Factuality Evaluation"
- **Link:** https://arxiv.org/abs/2505.16973
- **Relevance:** Single-pass claim extraction + verification using fine-tuned Llama 3.1 8B. Dramatically faster than the multi-stage pipeline (FActScore/SAFE). Could replace MiniCheck's multi-call approach.
- **Why we track but don't adopt yet:** Very recent (2025). The fine-tuned model is specific to VeriScore's paradigm. Needs validation on our comparative use case. MiniCheck is more established and battle-tested.

### 12.3 Papers on LLM-as-Judge Reliability (Meta-Evaluation)

These papers inform how much we should trust our Tier 3 judge and what mitigations are necessary.

#### Justice or Prejudice / CALM (Ye et al., NeurIPS 2024 Workshop)
- **Paper:** "Justice or Prejudice? Quantifying Biases in LLM-as-a-Judge"
- **Link:** https://arxiv.org/abs/2410.02736
- **Key finding:** Identifies **12 types of bias** in LLM judges. Beyond position and verbosity bias, includes knowledge bias (judges prefer responses that align with their training data), format bias (judges prefer markdown/structured output), and concreteness bias (judges prefer specific examples even if generic answers are more appropriate).
- **Impact on our design:** Our judge prompt must avoid triggering format bias. We should NOT ask the judge to evaluate formatting separately if the candidate prompt intentionally changes format. The rubric should focus on content quality, not surface presentation.

#### PoLL — Panel of Diverse Models (Verga et al., arXiv 2024)
- **Paper:** "Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models"
- **Link:** https://arxiv.org/abs/2404.18796
- **Key finding:** A panel of 3 smaller diverse models (Command R + Haiku + GPT-3.5) outperforms a single GPT-4 judge. Cohen's Kappa 0.763 vs GPT-4's 0.627. Also 7-8x cheaper.
- **Impact on our design:** For production deployments, running Tier 3 with a panel of 3 diverse Ollama models (e.g., llama3.2 + mistral + phi-3) and taking majority vote could outperform a single larger model. This is a Phase 2 enhancement — adds complexity but significant reliability improvement.

#### Empirical Study of Fine-Tuned Judges (arXiv 2024)
- **Paper:** "An Empirical Study of LLM-as-a-Judge for LLM Evaluation: Fine-tuned Judge Models are Task-specific Classifiers"
- **Link:** https://arxiv.org/abs/2403.02839
- **Key finding:** Fine-tuned judges (JudgeLM, PandaLM, Auto-J, Prometheus) degenerate into task-specific classifiers. They lose generalization and don't benefit from prompt engineering (ICL, CoT) that helps general-purpose models. Closed-source models with prompt engineering may be more reliable.
- **Impact on our design:** Validates our choice of using general-purpose Ollama models (llama3.2, mistral) with a well-crafted prompt rather than fine-tuned judge models. The flexibility to adapt the rubric per use case is more valuable than marginally better scores on a fixed evaluation distribution.

#### OffsetBias (Park et al., EMNLP 2024 Findings)
- **Paper:** "OffsetBias: Leveraging Debiased Data for Tuning Evaluators"
- **Link:** https://arxiv.org/abs/2407.06551
- **Key finding:** Constructs debiased preference datasets by generating adversarial off-topic inputs and clearly bad responses. Fine-tuning on this data reduces length bias, concreteness bias, and other surface-level biases.
- **Impact on our design:** If we ever fine-tune a judge specifically for regression detection, this paper's methodology for constructing debiased training data is the approach to follow. For Phase 1, general-purpose models with position-swap mitigation are sufficient.

### 12.4 The Most Directly Relevant Paper

#### "(Why) Is My Prompt Getting Worse?" (Ma et al., CAIN 2024)
- **Paper:** "(Why) Is My Prompt Getting Worse? Rethinking Regression Testing for Evolving LLM APIs"
- **Link:** https://arxiv.org/abs/2311.11123
- **Key finding:** **58.8% of prompt+model combinations experience accuracy drops over API updates, with 70.2% of those dropping >5%.** API updates change not just performance but the relative ranking of prompt strategies — Prompt A vs Prompt B can flip after an API update.
- **Impact on our project:** This is the empirical validation that our problem is real and significant. Nearly 60% of configurations regress. The paper also argues that traditional software testing concepts need fundamental rethinking for LLMs due to non-determinism, prompting brittleness, and different notions of correctness.
- **What they don't solve:** The paper documents the problem and proposes rethinking, but doesn't build a tool. That's exactly the gap prompt-shadow fills.

### 12.5 Research-Informed Pipeline Refinements

Based on the full paper survey, these refinements to our pipeline design:

| Finding | Source Paper | Pipeline Change |
|---|---|---|
| BERTScore misses negation/factual errors | MENLI (TACL 2023) | NLI scorer is essential, not optional. Validates our Tier 1 dual-signal approach. |
| Sentence-level NLI aggregation outperforms document-level | SummaC (TACL 2022) | Our sentence-decompose → cross-pair NLI approach is the established best practice. |
| 770M model matches GPT-4 for fact-checking | MiniCheck (EMNLP 2024) | Tier 2 achieves production-grade quality at $0 cost. |
| CoT before scoring improves judge quality | G-Eval (arXiv 2023) | Our judge prompt requests reasoning before scores. |
| Position bias is significant (up to 15% swing) | MT-Bench (NeurIPS 2023) | Double-pass with A/B swap for flagged pairs. |
| Panel of diverse judges > single strong judge | PoLL (arXiv 2024) | Phase 2: multi-model judge panel with majority vote. |
| Fine-tuned judges lose generalization | Empirical Study (arXiv 2024) | Use general-purpose models with prompt engineering, not fine-tuned judges. |
| 12 bias types in LLM judges | CALM (NeurIPS 2024) | Rubric must avoid triggering format/concreteness bias. |
| 58.8% of prompt configs regress on API updates | Ma et al. (CAIN 2024) | Validates the entire project premise. |
| AlignScore (355M) matches GPT-4 on alignment | AlignScore (ACL 2023) | Future Tier 1 addition as fast alignment pre-filter. |

### 12.6 Papers to Monitor for Future Phases

| Paper | Why Monitor |
|---|---|
| Prometheus 2 (EMNLP 2024) | Open-source judge model — potential replacement for general Ollama models in Tier 3 |
| VeriFastScore (arXiv 2025) | Single-pass fact extraction+verification — could replace MiniCheck pipeline |
| GEM / Mutual Information (ICLR 2025) | Information-theoretic comparison metric — novel signal source |
| DiscoScore (EACL 2023) | Discourse coherence scoring — catches structural degradation beyond format |

---

*Last updated: 2026-04-19*
