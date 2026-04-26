from __future__ import annotations

import math

# Minimum pairs before any verdict other than INSUFFICIENT_DATA is issued.
# Below this threshold rates are too noisy to trust at any confidence level.
MIN_PAIRS_FOR_VERDICT = 50

# Minimum N specifically for judge_regression_rate — the LLM judge only runs on
# ~5-10% of pairs, so the effective sample for that metric is much smaller.
MIN_JUDGED_FOR_VERDICT = 20

# Pairs needed before we call a result "high confidence" — used by the
# deploy-ready checklist and confidence countdown.
MIN_PAIRS_HIGH_CONFIDENCE = 200

# Z-score for 95% two-sided confidence interval.
_Z95 = 1.96


def wilson_ci(observed_rate: float, n: int) -> tuple[float, float]:
    """Wilson score confidence interval for a proportion.

    Preferred over normal approximation because it stays inside [0, 1] and is
    accurate at boundary rates (0%, 100%) and small N where normal approx breaks.

    Returns (lower, upper) both in [0.0, 1.0].
    """
    if n == 0:
        return (0.0, 1.0)

    p = observed_rate
    z = _Z95
    z2 = z * z
    # Proportion form: denominator is (1 + z²/n), numerator is (p + z²/(2n)).
    # Equivalent to count form (n·p + z²/2)/(n + z²) but kept in [0,1] units throughout.
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def proportion_z_test(observed_rate: float, threshold: float, n: int) -> tuple[float, float, bool]:
    """One-sided z-test: is observed_rate significantly greater than threshold?

    H0: true rate <= threshold
    H1: true rate > threshold

    Returns (z_score, p_value, is_significant).
    is_significant is True when p_value < 0.05 (95% confidence the rate exceeds threshold).
    """
    if n == 0:
        return (0.0, 1.0, False)

    std_err = math.sqrt(threshold * (1 - threshold) / n)
    if std_err == 0:
        # threshold is exactly 0 or 1 — degenerate case
        return (0.0, 1.0, False)

    z = (observed_rate - threshold) / std_err
    # One-sided p-value: P(Z > z) under standard normal
    p_value = 1.0 - _standard_normal_cdf(z)
    return (round(z, 4), round(p_value, 4), p_value < 0.05)


def metric_significance(
    metric_name: str,
    observed_rate: float,
    unsafe_threshold: float,
    n: int,
) -> dict:
    """Return significance metadata for a single rate metric.

    Keys in the returned dict:
        ci_lower, ci_upper       — 95% Wilson CI
        z_score, p_value         — one-sided z-test against the UNSAFE threshold
        is_significant           — True when result is statistically reliable
        n                        — sample size used
    """
    lower, upper = wilson_ci(observed_rate, n)
    z, p, sig = proportion_z_test(observed_rate, unsafe_threshold, n)
    return {
        "ci_lower": round(lower, 4),
        "ci_upper": round(upper, 4),
        "z_score": z,
        "p_value": p,
        "is_significant": sig,
        "n": n,
    }


def _standard_normal_cdf(z: float) -> float:
    """Cumulative distribution function of the standard normal using math.erf.

    Accurate to ~7 decimal places — sufficient for p-value computation.
    No scipy dependency.
    """
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))