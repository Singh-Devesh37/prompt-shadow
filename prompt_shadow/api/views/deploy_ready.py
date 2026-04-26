from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.alerting.verdict import SAFE_THRESHOLDS, compute_verdict_for_hash
from prompt_shadow.api.serializers import DeployReadySerializer
from prompt_shadow.comparison.significance import MIN_PAIRS_HIGH_CONFIDENCE
from prompt_shadow.store.alias_resolver import resolve_candidate_hash

_COST_DELTA_WARN_PCT = 20.0  # cost increase above this is flagged


@api_view(["GET"])
def deploy_ready(request: Request) -> Response:
    """GET /deploy-ready?candidate_hash=<hash>

    Returns a structured checklist that answers: "Can I deploy this candidate
    prompt right now?" Each checklist item has a passed flag and a human-readable
    detail string. overall is READY, NOT_READY, or NEEDS_MORE_DATA.
    """
    raw_param = request.query_params.get("candidate_hash", "").strip()
    if not raw_param:
        return Response({"error": "candidate_hash is required"}, status=status.HTTP_400_BAD_REQUEST)

    candidate_hash, alias_err = resolve_candidate_hash(raw_param)
    if alias_err:
        return Response({"error": alias_err}, status=status.HTTP_404_NOT_FOUND)

    data = compute_verdict_for_hash(candidate_hash)
    if data is None:
        return Response(
            {"error": "No pairs found for this candidate_hash"},
            status=status.HTTP_404_NOT_FOUND,
        )

    readiness = data["readiness"]
    metrics = data["metrics"]
    verdict = data["verdict"]

    checklist = _build_checklist(readiness, metrics, verdict)
    overall = _overall_status(checklist, readiness)

    payload = {
        "candidate_prompt_hash": candidate_hash,
        "overall": overall,
        "checklist": checklist,
    }
    return Response(DeployReadySerializer(payload).data)


def _build_checklist(readiness: dict, metrics: dict, verdict: str) -> list[dict]:
    checks = []

    # 1. Enough data?
    hc = readiness["is_high_confidence"]
    collected = readiness["pairs_collected"]
    needed = readiness["pairs_needed_for_confidence"]
    eta = readiness["eta_confidence_hours"]
    if hc:
        detail = f"{collected} pairs collected (≥{needed} required for high confidence)"
    elif eta is not None:
        detail = f"Only {collected}/{needed} pairs — estimated {eta}h at current traffic rate"
    else:
        detail = f"Only {collected}/{needed} pairs — no recent traffic to estimate ETA"
    checks.append({"check": "sufficient_data", "passed": hc, "detail": detail})

    # 2. Verdict is SAFE?
    is_safe = verdict == "SAFE"
    checks.append({
        "check": "verdict_safe",
        "passed": is_safe,
        "detail": f"Current verdict: {verdict}",
    })

    # 3. No contradictions
    cr = metrics["contradiction_rate"]
    cr_safe = SAFE_THRESHOLDS["contradiction_rate"]
    checks.append({
        "check": "no_contradictions",
        "passed": cr <= cr_safe,
        "detail": f"Contradiction rate {cr:.2%} (threshold ≤{cr_safe:.0%})",
    })

    # 4. No format regressions
    fr = metrics["format_regression_rate"]
    fr_safe = SAFE_THRESHOLDS["format_regression_rate"]
    checks.append({
        "check": "no_format_regressions",
        "passed": fr <= fr_safe,
        "detail": f"Format regression rate {fr:.2%} (threshold ≤{fr_safe:.0%})",
    })

    # 5. No refusal mismatches
    rm = metrics["refusal_mismatch_rate"]
    rm_safe = SAFE_THRESHOLDS["refusal_mismatch_rate"]
    checks.append({
        "check": "no_refusal_mismatches",
        "passed": rm <= rm_safe,
        "detail": f"Refusal mismatch rate {rm:.2%} (threshold ≤{rm_safe:.0%})",
    })

    # 6. Semantic similarity
    f1 = metrics["avg_bertscore_f1"]
    f1_min = SAFE_THRESHOLDS["avg_bertscore_f1_min"]
    checks.append({
        "check": "semantic_similarity",
        "passed": f1 >= f1_min,
        "detail": f"Avg BERTScore F1 {f1:.4f} (minimum {f1_min})",
    })

    # 7. Cost delta
    cost_delta = metrics["avg_cost_delta_pct"]
    cost_ok = cost_delta <= _COST_DELTA_WARN_PCT
    direction = "cheaper" if cost_delta < 0 else "more expensive"
    checks.append({
        "check": "cost_acceptable",
        "passed": cost_ok,
        "detail": f"Avg cost delta {cost_delta:+.1f}% ({direction}; alert threshold +{_COST_DELTA_WARN_PCT:.0f}%)",
    })

    return checks


def _overall_status(checklist: list[dict], readiness: dict) -> str:
    if not readiness["is_verdict_ready"]:
        return "NEEDS_MORE_DATA"
    # Sufficient-data check failing means we need more pairs, not that metrics are bad.
    sufficient = next((c for c in checklist if c["check"] == "sufficient_data"), None)
    if sufficient and not sufficient["passed"]:
        return "NEEDS_MORE_DATA"
    if all(item["passed"] for item in checklist):
        return "READY"
    return "NOT_READY"
