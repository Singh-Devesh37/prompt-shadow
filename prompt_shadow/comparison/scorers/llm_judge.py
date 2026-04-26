from __future__ import annotations

import json
import logging
import re
from typing import Any

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO

logger = logging.getLogger(__name__)

_CRITERIA = ("correctness", "completeness", "clarity", "helpfulness")
_REGRESSION_THRESHOLD = 2  # score drop of 2+ points = regression

_JUDGE_SYSTEM_PROMPT = """\
You are an expert evaluator comparing two AI assistant responses to the same user query.
Evaluate Response A and Response B on specific criteria.
Be objective. Do not assume either response is the original or new version.\
"""

_JUDGE_USER_TEMPLATE = """\
## User Query
{user_query}

## Response A
{response_a}

## Response B
{response_b}

## Evaluation Criteria

For each criterion, score both responses 1-5:

**Correctness** (1-5): Factual accuracy, avoids hallucination.
**Completeness** (1-5): Addresses all parts of the query with sufficient detail.
**Clarity** (1-5): Well-structured, easy to follow, appropriate formatting.
**Helpfulness** (1-5): Would actually help the user accomplish their goal.

## Instructions
1. Write your reasoning for each criterion, citing specific phrases.
2. Provide scores in the required JSON format.
3. Determine if Response B is a regression from A (score drop of 2+ on any criterion).

## Required Output Format
```json
{{
  "reasoning": {{
    "correctness": "...",
    "completeness": "...",
    "clarity": "...",
    "helpfulness": "..."
  }},
  "scores": {{
    "correctness": {{"A": 0, "B": 0}},
    "completeness": {{"A": 0, "B": 0}},
    "clarity": {{"A": 0, "B": 0}},
    "helpfulness": {{"A": 0, "B": 0}}
  }},
  "overall_winner": "A or B or tie",
  "regression_detected": false,
  "regression_criteria": []
}}
```\
"""


class LLMJudgeScorer(BaseScorer):
    """LLM-as-Judge pairwise comparison with double-pass position bias mitigation.

    Default: Ollama local (free). Configurable to OpenAI API.
    Double-pass: run with prod=A/cand=B then prod=B/cand=A, average scores.
    Single-pass is used for the random 5% sample; double-pass for hard-flagged pairs.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        backend: str = "ollama",
        ollama_base_url: str = "http://localhost:11434",
        openai_api_key: str = "",
        double_pass: bool = True,
    ) -> None:
        self._model = model
        self._backend = backend
        self._ollama_url = ollama_base_url
        self._openai_key = openai_api_key
        self._double_pass = double_pass

    @property
    def name(self) -> str:
        return "llm_judge"

    @property
    def tier(self) -> ScorerTier:
        return ScorerTier.TIER_3

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        try:
            if self._double_pass:
                result = await self._double_pass_judge(pair)
            else:
                result = await self._single_pass_judge(
                    pair.user_query,
                    pair.production_content,
                    pair.candidate_content,
                )
            return self._build_result(result, pair)
        except Exception as exc:
            logger.warning("llm_judge failed pair_id=%s: %s", pair.pair_id, exc)
            return _error_result()

    async def _double_pass_judge(self, pair: ShadowPairDTO) -> dict:
        """Average two passes with swapped A/B positions."""
        r1 = await self._single_pass_judge(
            pair.user_query, pair.production_content, pair.candidate_content
        )
        r2 = await self._single_pass_judge(
            pair.user_query, pair.candidate_content, pair.production_content
        )
        return _merge_double_pass(r1, r2)

    async def _single_pass_judge(
        self, user_query: str, response_a: str, response_b: str
    ) -> dict:
        prompt = _JUDGE_USER_TEMPLATE.format(
            user_query=user_query,
            response_a=response_a[:2000],
            response_b=response_b[:2000],
        )
        raw = await self._call_llm(prompt)
        return _parse_judge_response(raw)

    async def _call_llm(self, user_prompt: str) -> str:
        if self._backend == "ollama":
            return await _call_ollama(
                self._ollama_url, self._model, _JUDGE_SYSTEM_PROMPT, user_prompt
            )
        if self._backend == "openai":
            return await _call_openai(
                self._openai_key, self._model, _JUDGE_SYSTEM_PROMPT, user_prompt
            )
        raise ValueError(f"Unknown judge backend: {self._backend!r}")

    def _build_result(self, parsed: dict, pair: ShadowPairDTO) -> ScorerResult:
        scores = parsed.get("scores", {})
        regression = parsed.get("regression_detected", False)
        regression_criteria = parsed.get("regression_criteria", [])

        # Derive a 0-1 score: average candidate score across criteria, normalised to 5
        cand_scores = [
            scores.get(c, {}).get("candidate", 3) for c in _CRITERIA
            if c in scores
        ]
        avg_candidate = sum(cand_scores) / len(cand_scores) if cand_scores else 3.0
        normalised = avg_candidate / 5.0

        flags: list[str] = []
        if regression:
            flags.append(f"regression({','.join(regression_criteria)})")

        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=normalised,
            flags=flags,
            metadata={
                "scores": scores,
                "overall_winner": parsed.get("overall_winner", "tie"),
                "regression_detected": regression,
                "regression_criteria": regression_criteria,
                "reasoning": parsed.get("reasoning", {}),
                "position_bias_corrected": self._double_pass,
                "judge_model": self._model,
            },
            route_to_next_tier=False,
            route_reason=None,
        )


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

async def _call_ollama(base_url: str, model: str, system: str, user: str) -> str:
    import httpx

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{base_url}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


async def _call_openai(api_key: str, model: str, system: str, user: str) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=api_key)
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Result parsing + double-pass merge
# ---------------------------------------------------------------------------

def _parse_judge_response(raw: str) -> dict:
    """Extract JSON block from model output. Models often wrap it in prose."""
    try:
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        json_str = match.group(1) if match else raw
        return json.loads(json_str)
    except Exception:
        return {
            "scores": {},
            "overall_winner": "tie",
            "regression_detected": False,
            "regression_criteria": [],
            "reasoning": {"parse_error": raw[:200]},
        }


def _merge_double_pass(r1: dict, r2: dict) -> dict:
    """Average scores from both passes, accounting for the A/B swap.

    In r1: production=A, candidate=B.
    In r2: production=B, candidate=A. So in r2, "B" is the production score.
    """
    merged_scores: dict[str, dict[str, float]] = {}
    for criterion in _CRITERIA:
        s1 = r1.get("scores", {}).get(criterion, {})
        s2 = r2.get("scores", {}).get(criterion, {})
        prod_avg = (s1.get("A", 3.0) + s2.get("B", 3.0)) / 2
        cand_avg = (s1.get("B", 3.0) + s2.get("A", 3.0)) / 2
        merged_scores[criterion] = {"production": prod_avg, "candidate": cand_avg}

    regression_criteria = [
        c for c, s in merged_scores.items()
        if s["production"] - s["candidate"] >= _REGRESSION_THRESHOLD
    ]

    return {
        "scores": merged_scores,
        "overall_winner": _overall_winner(merged_scores),
        "regression_detected": len(regression_criteria) > 0,
        "regression_criteria": regression_criteria,
        "reasoning": r1.get("reasoning", {}),
    }


def _overall_winner(scores: dict) -> str:
    prod_total = sum(s.get("production", 3) for s in scores.values())
    cand_total = sum(s.get("candidate", 3) for s in scores.values())
    if abs(prod_total - cand_total) < 1:
        return "tie"
    return "production" if prod_total > cand_total else "candidate"


def _error_result() -> ScorerResult:
    return ScorerResult(
        scorer_name="llm_judge",
        tier=ScorerTier.TIER_3,
        score=0.0,
        flags=["computation_error"],
        metadata={"error": True},
        route_to_next_tier=False,
    )
