from __future__ import annotations

import re
import time

# SHA-256 produces exactly 64 lowercase hex characters.
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Alias format: lowercase alphanumeric words joined by single hyphens.
# Examples: "support-v3", "concise-2026-04", "current".
ALIAS_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

# In-process TTL cache: alias → (resolved_hash, cached_at_monotonic)
_TTL_SECONDS = 60.0
_cache: dict[str, tuple[str, float]] = {}


def is_raw_hash(value: str) -> bool:
    return bool(_HEX64_RE.match(value))


def invalidate_alias_cache(alias: str) -> None:
    """Remove an alias from the in-process cache. Call after DELETE /aliases/{alias}."""
    _cache.pop(alias, None)


def resolve_candidate_hash(param: str) -> tuple[str, str | None]:
    """Resolve a candidate_hash query parameter to a SHA-256 hash.

    If *param* is already a 64-char hex string it is returned unchanged.
    Otherwise it is treated as an alias: checked in the TTL cache first,
    then looked up in PromptAlias on a cache miss.

    Returns:
        (resolved_hash, None)            — success
        ("",           error_message)    — alias not found; caller should 404
    """
    if is_raw_hash(param):
        return param, None

    cached = _cache.get(param)
    if cached is not None:
        resolved_hash, cached_at = cached
        if time.monotonic() - cached_at < _TTL_SECONDS:
            return resolved_hash, None

    from prompt_shadow.store.models import PromptAlias

    try:
        obj = PromptAlias.objects.get(alias=param)
        _cache[param] = (obj.prompt_hash, time.monotonic())
        return obj.prompt_hash, None
    except PromptAlias.DoesNotExist:
        return "", f"alias '{param}' not registered"
