from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

_TIMEOUT = 5.0
_RETRY_ATTEMPTS = 2


def dispatch_alert(
    *,
    channel: str,
    webhook_url: str,
    candidate_prompt_hash: str,
    previous_verdict: str | None,
    current_verdict: str,
) -> None:
    """Fire a verdict-change alert to the configured channel.

    Tries up to _RETRY_ATTEMPTS times. Swallows all exceptions — callers
    must not depend on this returning successfully.
    """
    if channel == "slack":
        payload = _slack_payload(candidate_prompt_hash, previous_verdict, current_verdict)
    else:
        payload = _webhook_payload(candidate_prompt_hash, previous_verdict, current_verdict)

    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            resp = httpx.post(webhook_url, json=payload, timeout=_TIMEOUT)
            resp.raise_for_status()
            logger.info(
                "alert dispatched channel=%s hash=%s verdict=%s",
                channel, candidate_prompt_hash[:12], current_verdict,
            )
            return
        except Exception as exc:
            if attempt == _RETRY_ATTEMPTS:
                logger.warning(
                    "alert dispatch failed after %d attempts channel=%s hash=%s: %s",
                    _RETRY_ATTEMPTS, channel, candidate_prompt_hash[:12], exc,
                )
            else:
                logger.debug("alert dispatch attempt %d failed: %s — retrying", attempt, exc)


def _webhook_payload(
    candidate_prompt_hash: str,
    previous_verdict: str | None,
    current_verdict: str,
) -> dict:
    return {
        "candidate_prompt_hash": candidate_prompt_hash,
        "previous_verdict": previous_verdict,
        "current_verdict": current_verdict,
        "event": "verdict_changed",
    }


def _slack_payload(
    candidate_prompt_hash: str,
    previous_verdict: str | None,
    current_verdict: str,
) -> dict:
    prev_label = previous_verdict or "none"
    text = (
        f":rotating_light: *Shadow verdict changed*\n"
        f"Hash: `{candidate_prompt_hash[:16]}…`\n"
        f"{prev_label} → *{current_verdict}*"
    )
    return {"text": text}
