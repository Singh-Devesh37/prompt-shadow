from __future__ import annotations

import hashlib


def substitute_candidate_prompt(
    messages: list[dict], candidate_prompt: str
) -> list[dict]:
    """Return a copy of messages with the system message replaced by candidate_prompt.

    If no system message exists, one is prepended. Original list is never mutated.
    """
    result = [dict(m) for m in messages]
    for i, msg in enumerate(result):
        if msg.get("role") == "system":
            result[i] = {**msg, "content": candidate_prompt}
            return result
    return [{"role": "system", "content": candidate_prompt}] + result


def hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def extract_system_prompt(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "system":
            return msg.get("content", "")
    return ""
