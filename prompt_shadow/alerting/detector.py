from __future__ import annotations

import logging
from datetime import datetime, timezone

from prompt_shadow.alerting.dispatcher import dispatch_alert
from prompt_shadow.alerting.verdict import compute_verdict_for_hash, VERDICT_ORDER

logger = logging.getLogger(__name__)


def check_and_alert(rule) -> None:
    """Evaluate the current verdict for a single AlertRule and fire if changed.

    First-run baseline: if last_verdict is None this is the first observation.
    We record the verdict without firing so there is always a stable reference
    point before alerting.

    Upgrade-only suppression: only alerts when the verdict worsens (moves later
    in VERDICT_ORDER). Improvements are recorded silently — returning to SAFE
    after UNSAFE is not an alert, just an update.
    """
    from prompt_shadow.store.models import AlertRule

    data = compute_verdict_for_hash(rule.candidate_prompt_hash)
    if data is None:
        logger.debug("no pairs yet for rule id=%s hash=%s", rule.id, rule.candidate_prompt_hash[:12])
        return

    current_verdict = data["verdict"]
    previous_verdict = rule.last_verdict

    if previous_verdict is None:
        # First observation — establish baseline, no alert.
        AlertRule.objects.filter(pk=rule.pk).update(last_verdict=current_verdict)
        logger.info(
            "alert baseline set rule_id=%s hash=%s verdict=%s",
            rule.id, rule.candidate_prompt_hash[:12], current_verdict,
        )
        return

    if current_verdict == previous_verdict:
        return

    # Check whether verdict worsened (higher index in VERDICT_ORDER = worse).
    prev_rank = VERDICT_ORDER.index(previous_verdict) if previous_verdict in VERDICT_ORDER else -1
    curr_rank = VERDICT_ORDER.index(current_verdict) if current_verdict in VERDICT_ORDER else -1
    verdict_worsened = curr_rank > prev_rank

    AlertRule.objects.filter(pk=rule.pk).update(
        last_verdict=current_verdict,
        last_triggered_at=datetime.now(tz=timezone.utc) if verdict_worsened else rule.last_triggered_at,
    )

    if verdict_worsened:
        logger.info(
            "verdict worsened rule_id=%s hash=%s %s→%s — dispatching alert",
            rule.id, rule.candidate_prompt_hash[:12], previous_verdict, current_verdict,
        )
        dispatch_alert(
            channel=rule.channel,
            webhook_url=rule.webhook_url,
            candidate_prompt_hash=rule.candidate_prompt_hash,
            previous_verdict=previous_verdict,
            current_verdict=current_verdict,
        )
    else:
        logger.info(
            "verdict improved rule_id=%s hash=%s %s→%s — no alert",
            rule.id, rule.candidate_prompt_hash[:12], previous_verdict, current_verdict,
        )


def run_check_cycle() -> int:
    """Check all active alert rules. Returns the number of rules evaluated."""
    from prompt_shadow.store.models import AlertRule

    rules = list(AlertRule.objects.filter(is_active=True))
    for rule in rules:
        try:
            check_and_alert(rule)
        except Exception as exc:
            logger.warning("error checking rule_id=%s: %s", rule.id, exc)
    return len(rules)
