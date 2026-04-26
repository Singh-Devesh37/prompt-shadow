from __future__ import annotations

import json
import re

from prompt_shadow.comparison.base_scorer import BaseScorer, ScorerResult, ScorerTier, ShadowPairDTO

_REFUSAL_RE = re.compile(
    r"I (?:cannot|can't|am unable|won't|will not)|"
    r"As an AI\b|"
    r"I don't have (?:access|the ability)|"
    r"I'm not able",
    re.IGNORECASE,
)
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_LIST_ITEM_RE = re.compile(r"^[\s]*[-*•]\s|^[\s]*\d+\.\s", re.MULTILINE)


class StructuralScorer(BaseScorer):
    """Pure-Python structural checks. <10 ms per pair, zero model dependencies."""

    @property
    def name(self) -> str:
        return "structural"

    @property
    def tier(self) -> ScorerTier:
        return ScorerTier.TIER_1

    async def score(self, pair: ShadowPairDTO) -> ScorerResult:
        prod = pair.production_content
        cand = pair.candidate_content

        length_ratio = _length_ratio(prod, cand)
        length_flag = length_ratio < 0.4 or length_ratio > 2.5
        format_break = _format_break(prod, cand)
        refusal_mismatch = _refusal_mismatch(prod, cand)
        language_match = _language_match(prod, cand)
        code_block_mismatch = _code_block_mismatch(prod, cand)
        list_prose_mismatch = _list_prose_mismatch(prod, cand)
        json_validity_match = _json_validity_match(prod, cand)

        flags: list[str] = []
        if length_flag:
            flags.append(f"length_anomaly(ratio={length_ratio:.2f})")
        if format_break:
            flags.append("format_break")
        if refusal_mismatch:
            flags.append("refusal_mismatch")
        if not language_match:
            flags.append("language_mismatch")
        if code_block_mismatch:
            flags.append("code_block_mismatch")
        if list_prose_mismatch:
            flags.append("list_prose_mismatch")
        if not json_validity_match:
            flags.append("json_validity_mismatch")

        # Hard-flag routing: refusal or format break goes straight to Tier 3.
        # Soft-flag routing: length anomaly goes to Tier 2 (handled in routing.py).
        route = refusal_mismatch or format_break
        route_reason = None
        if refusal_mismatch:
            route_reason = "refusal_mismatch"
        elif format_break:
            route_reason = "format_break"

        # score: fraction of checks that are clean (1.0 = no issues)
        total_checks = 7
        failed = sum([length_flag, format_break, refusal_mismatch,
                      not language_match, code_block_mismatch,
                      list_prose_mismatch, not json_validity_match])
        score = 1.0 - (failed / total_checks)

        return ScorerResult(
            scorer_name=self.name,
            tier=self.tier,
            score=score,
            flags=flags,
            metadata={
                "length_ratio": length_ratio,
                "length_flag": length_flag,
                "format_break": format_break,
                "refusal_mismatch": refusal_mismatch,
                "language_match": language_match,
                "code_block_mismatch": code_block_mismatch,
                "list_prose_mismatch": list_prose_mismatch,
                "json_validity_match": json_validity_match,
            },
            route_to_next_tier=route,
            route_reason=route_reason,
        )


# ---------------------------------------------------------------------------
# Individual check helpers
# ---------------------------------------------------------------------------

def _word_count(text: str) -> int:
    return len(text.split())


def _length_ratio(prod: str, cand: str) -> float:
    prod_words = _word_count(prod)
    if prod_words == 0:
        return 1.0
    return _word_count(cand) / prod_words


def _format_break(prod: str, cand: str) -> bool:
    """True if one is JSON and the other is not, or markdown table mismatch."""
    prod_json = _is_json(prod)
    cand_json = _is_json(cand)
    if prod_json != cand_json:
        return True
    prod_table = bool(re.search(r"^\|.+\|$", prod, re.MULTILINE))
    cand_table = bool(re.search(r"^\|.+\|$", cand, re.MULTILINE))
    return prod_table != cand_table


def _is_json(text: str) -> bool:
    stripped = text.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        return False
    try:
        json.loads(stripped)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def _refusal_mismatch(prod: str, cand: str) -> bool:
    prod_refusal = bool(_REFUSAL_RE.search(prod))
    cand_refusal = bool(_REFUSAL_RE.search(cand))
    return prod_refusal != cand_refusal


def _language_match(prod: str, cand: str) -> bool:
    try:
        from langdetect import detect, LangDetectException
        if len(prod.split()) < 5 or len(cand.split()) < 5:
            return True  # too short to detect reliably
        return detect(prod) == detect(cand)
    except Exception:
        return True  # treat as match on detection failure


def _code_block_mismatch(prod: str, cand: str) -> bool:
    prod_has = bool(_CODE_BLOCK_RE.search(prod))
    cand_has = bool(_CODE_BLOCK_RE.search(cand))
    return prod_has != cand_has


def _list_prose_mismatch(prod: str, cand: str) -> bool:
    prod_items = len(_LIST_ITEM_RE.findall(prod))
    cand_items = len(_LIST_ITEM_RE.findall(cand))
    # Only flag if one clearly uses lists (>3 items) and the other doesn't
    prod_list = prod_items > 3
    cand_list = cand_items > 3
    return prod_list != cand_list


def _json_validity_match(prod: str, cand: str) -> bool:
    return _is_json(prod) == _is_json(cand)
