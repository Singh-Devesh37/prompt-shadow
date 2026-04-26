from __future__ import annotations

import time
import uuid
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from django.test import Client

from prompt_shadow.interceptor.prompt_substitution import hash_prompt
from prompt_shadow.store.alias_resolver import ALIAS_RE, is_raw_hash, resolve_candidate_hash

PROMPT_TEXT = "You are a concise support agent. Answer in 2-3 sentences."
PROMPT_HASH = hash_prompt(PROMPT_TEXT)


@pytest.fixture
def client():
    return Client()


# ---------------------------------------------------------------------------
# Unit: alias_resolver
# ---------------------------------------------------------------------------

def test_is_raw_hash_accepts_64_char_hex():
    assert is_raw_hash("a" * 64)
    assert is_raw_hash(PROMPT_HASH)


def test_is_raw_hash_rejects_short():
    assert not is_raw_hash("abc123")
    assert not is_raw_hash("support-v3")


def test_is_raw_hash_rejects_uppercase():
    assert not is_raw_hash("A" * 64)


def test_alias_re_accepts_valid_slugs():
    for slug in ["v3", "support-v3", "concise-2026-04", "current", "a1b2-c3"]:
        assert ALIAS_RE.match(slug), f"Expected match: {slug}"


def test_alias_re_rejects_invalid_slugs():
    for slug in ["UPPER", "has space", "-leading", "trailing-", "double--hyphen", ""]:
        assert not ALIAS_RE.match(slug), f"Expected no match: {slug}"


@pytest.mark.django_db
def test_resolve_raw_hash_passthrough():
    resolved, err = resolve_candidate_hash(PROMPT_HASH)
    assert err is None
    assert resolved == PROMPT_HASH


@pytest.mark.django_db
def test_resolve_unknown_alias_returns_error():
    resolved, err = resolve_candidate_hash("not-registered")
    assert resolved == ""
    assert "not-registered" in err
    assert err is not None


@pytest.mark.django_db
def test_resolve_registered_alias():
    from prompt_shadow.store.models import PromptAlias
    PromptAlias.objects.create(alias="support-v3", prompt_hash=PROMPT_HASH)

    resolved, err = resolve_candidate_hash("support-v3")
    assert err is None
    assert resolved == PROMPT_HASH


# ---------------------------------------------------------------------------
# API: POST /aliases
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_create_alias_returns_201(client):
    resp = client.post(
        "/aliases",
        {"alias": "support-v3", "prompt": PROMPT_TEXT, "description": "concise agent v3"},
        content_type="application/json",
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["alias"] == "support-v3"
    assert data["prompt_hash"] == PROMPT_HASH
    assert data["description"] == "concise agent v3"
    assert "created_at" in data


@pytest.mark.django_db
def test_create_alias_computes_hash_from_prompt(client):
    other_prompt = "You are a helpful assistant."
    resp = client.post(
        "/aliases",
        {"alias": "helpful-v1", "prompt": other_prompt},
        content_type="application/json",
    )
    assert resp.status_code == 201
    assert resp.json()["prompt_hash"] == hash_prompt(other_prompt)


@pytest.mark.django_db
def test_create_alias_duplicate_returns_409(client):
    client.post("/aliases", {"alias": "v1", "prompt": PROMPT_TEXT}, content_type="application/json")
    resp = client.post("/aliases", {"alias": "v1", "prompt": PROMPT_TEXT}, content_type="application/json")
    assert resp.status_code == 409
    assert "already exists" in resp.json()["error"]


@pytest.mark.django_db
def test_create_alias_missing_alias_returns_400(client):
    resp = client.post("/aliases", {"prompt": PROMPT_TEXT}, content_type="application/json")
    assert resp.status_code == 400


@pytest.mark.django_db
def test_create_alias_missing_prompt_returns_400(client):
    resp = client.post("/aliases", {"alias": "v1"}, content_type="application/json")
    assert resp.status_code == 400


@pytest.mark.django_db
def test_create_alias_invalid_format_returns_400(client):
    for bad_alias in ["UPPER", "has space", "-leading", "trailing-"]:
        resp = client.post(
            "/aliases",
            {"alias": bad_alias, "prompt": PROMPT_TEXT},
            content_type="application/json",
        )
        assert resp.status_code == 400, f"Expected 400 for alias: {bad_alias!r}"


@pytest.mark.django_db
def test_multiple_aliases_can_point_to_same_hash(client):
    client.post("/aliases", {"alias": "current", "prompt": PROMPT_TEXT}, content_type="application/json")
    resp = client.post("/aliases", {"alias": "v3", "prompt": PROMPT_TEXT}, content_type="application/json")
    assert resp.status_code == 201
    assert resp.json()["prompt_hash"] == PROMPT_HASH


# ---------------------------------------------------------------------------
# API: GET /aliases
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_list_aliases_empty(client):
    resp = client.get("/aliases")
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.django_db
def test_list_aliases_returns_all(client):
    client.post("/aliases", {"alias": "v1", "prompt": "prompt one"}, content_type="application/json")
    client.post("/aliases", {"alias": "v2", "prompt": "prompt two"}, content_type="application/json")

    resp = client.get("/aliases")
    assert resp.status_code == 200
    aliases = [a["alias"] for a in resp.json()]
    assert "v1" in aliases
    assert "v2" in aliases


# ---------------------------------------------------------------------------
# API: DELETE /aliases/<alias>
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_delete_alias_returns_204(client):
    client.post("/aliases", {"alias": "to-delete", "prompt": PROMPT_TEXT}, content_type="application/json")
    resp = client.delete("/aliases/to-delete")
    assert resp.status_code == 204


@pytest.mark.django_db
def test_delete_alias_removes_it_from_list(client):
    client.post("/aliases", {"alias": "gone", "prompt": PROMPT_TEXT}, content_type="application/json")
    client.delete("/aliases/gone")

    resp = client.get("/aliases")
    aliases = [a["alias"] for a in resp.json()]
    assert "gone" not in aliases


@pytest.mark.django_db
def test_delete_alias_does_not_remove_pairs(client):
    """Deleting an alias must not touch ShadowPair rows."""
    from prompt_shadow.store.models import ShadowPair

    pair = ShadowPair.objects.create(
        id=uuid.uuid4(),
        production_prompt_hash="prod-hash",
        candidate_prompt_hash=PROMPT_HASH,
        request_payload={"messages": [], "model": "gpt-4o"},
        production_response={"content": "prod"},
        shadow_response={"content": "shadow"},
    )
    client.post("/aliases", {"alias": "safe-delete", "prompt": PROMPT_TEXT}, content_type="application/json")
    client.delete("/aliases/safe-delete")

    assert ShadowPair.objects.filter(id=pair.id).exists()


@pytest.mark.django_db
def test_delete_nonexistent_alias_returns_404(client):
    resp = client.delete("/aliases/does-not-exist")
    assert resp.status_code == 404
    assert "not registered" in resp.json()["error"]


# ---------------------------------------------------------------------------
# Integration: alias resolution in query views
# ---------------------------------------------------------------------------

@pytest.fixture
def pair_with_scores(db):
    """One scored pair under PROMPT_HASH."""
    from prompt_shadow.store.models import ComparisonScore, ShadowPair

    pair = ShadowPair.objects.create(
        id=uuid.uuid4(),
        production_prompt_hash="prod-hash",
        candidate_prompt_hash=PROMPT_HASH,
        request_payload={"messages": [{"role": "user", "content": "q"}], "model": "gpt-4o"},
        production_response={"content": "Production answer", "finish_reason": "stop"},
        shadow_response={"content": "Shadow answer", "finish_reason": "stop"},
        production_cost_usd=Decimal("0.0001"),
        shadow_cost_usd=Decimal("0.0001"),
    )
    ComparisonScore.objects.create(
        pair=pair, scorer_name="cost_delta", score=Decimal("1.0"), tier=1,
        metadata={"delta_usd": 0.0, "delta_pct": 0.0},
    )
    return pair


@pytest.mark.django_db
def test_summary_resolves_alias(client, pair_with_scores):
    client.post("/aliases", {"alias": "my-prompt", "prompt": PROMPT_TEXT}, content_type="application/json")
    resp = client.get("/summary?candidate_hash=my-prompt")
    # 404 is acceptable here (INSUFFICIENT_DATA or not found) —
    # the key assertion is it does NOT return alias-not-found error.
    assert resp.status_code in (200, 404)
    if resp.status_code == 404:
        assert "alias" not in resp.json().get("error", "")


@pytest.mark.django_db
def test_summary_unknown_alias_returns_alias_error(client):
    resp = client.get("/summary?candidate_hash=not-an-alias")
    assert resp.status_code == 404
    assert "not-an-alias" in resp.json()["error"]


@pytest.mark.django_db
def test_pairs_resolves_alias(client, pair_with_scores):
    client.post("/aliases", {"alias": "pairs-alias", "prompt": PROMPT_TEXT}, content_type="application/json")
    resp = client.get("/pairs?candidate_hash=pairs-alias")
    assert resp.status_code == 200
    assert resp.json()["count"] == 1


@pytest.mark.django_db
def test_cost_projection_resolves_alias(client, pair_with_scores):
    client.post("/aliases", {"alias": "cost-alias", "prompt": PROMPT_TEXT}, content_type="application/json")
    resp = client.get("/cost-projection?candidate_hash=cost-alias")
    assert resp.status_code == 200
    assert resp.json()["observed_pairs"] == 1


@pytest.mark.django_db
def test_divergence_unknown_alias_returns_alias_error(client):
    resp = client.get("/divergence?candidate_hash=ghost-alias")
    assert resp.status_code == 404
    assert "ghost-alias" in resp.json()["error"]


@pytest.mark.django_db
def test_format_regressions_unknown_alias_returns_alias_error(client):
    resp = client.get("/format-regressions?candidate_hash=ghost-alias")
    assert resp.status_code == 404
    assert "ghost-alias" in resp.json()["error"]


@pytest.mark.django_db
def test_raw_hash_still_works_after_alias_feature(client, pair_with_scores):
    """Passing the actual SHA-256 hash directly must still work — no regression."""
    resp = client.get(f"/pairs?candidate_hash={PROMPT_HASH}")
    assert resp.status_code == 200
    assert resp.json()["count"] == 1


# ---------------------------------------------------------------------------
# Alias resolver TTL cache
# ---------------------------------------------------------------------------

class TestAliasResolverTTLCache:
    def setup_method(self):
        from prompt_shadow.store import alias_resolver
        alias_resolver._cache.clear()

    def test_raw_hash_bypasses_cache_entirely(self):
        h = "a" * 64
        resolved, err = resolve_candidate_hash(h)
        assert resolved == h
        assert err is None

    def test_cache_miss_queries_db(self):
        fake_alias = MagicMock()
        fake_alias.prompt_hash = "f" * 64

        with patch("prompt_shadow.store.models.PromptAlias") as MockAlias:
            MockAlias.objects.get.return_value = fake_alias
            resolved, err = resolve_candidate_hash("my-alias")

        assert resolved == "f" * 64
        assert err is None
        MockAlias.objects.get.assert_called_once_with(alias="my-alias")

    def test_cache_hit_skips_db(self):
        from prompt_shadow.store import alias_resolver

        alias_resolver._cache["my-alias"] = ("f" * 64, time.monotonic())

        with patch("prompt_shadow.store.models.PromptAlias") as MockAlias:
            resolved, err = alias_resolver.resolve_candidate_hash("my-alias")

        assert resolved == "f" * 64
        assert err is None
        MockAlias.objects.get.assert_not_called()

    def test_expired_entry_re_fetches_from_db(self):
        from prompt_shadow.store import alias_resolver

        alias_resolver._cache["stale-alias"] = ("old" * 21 + "oo", time.monotonic() - 120)

        new_hash = "b" * 64
        fake_alias = MagicMock()
        fake_alias.prompt_hash = new_hash

        with patch("prompt_shadow.store.models.PromptAlias") as MockAlias:
            MockAlias.objects.get.return_value = fake_alias
            resolved, err = alias_resolver.resolve_candidate_hash("stale-alias")

        assert resolved == new_hash
        MockAlias.objects.get.assert_called_once()

    def test_invalidate_removes_entry(self):
        from prompt_shadow.store import alias_resolver
        from prompt_shadow.store.alias_resolver import invalidate_alias_cache

        alias_resolver._cache["to-remove"] = ("c" * 64, time.monotonic())
        invalidate_alias_cache("to-remove")

        assert "to-remove" not in alias_resolver._cache

    def test_invalidate_nonexistent_is_a_no_op(self):
        from prompt_shadow.store.alias_resolver import invalidate_alias_cache

        invalidate_alias_cache("ghost-alias")  # must not raise

    def test_unknown_alias_returns_error(self):
        with patch("prompt_shadow.store.models.PromptAlias") as MockAlias:
            MockAlias.DoesNotExist = Exception
            MockAlias.objects.get.side_effect = MockAlias.DoesNotExist("not found")
            resolved, err = resolve_candidate_hash("no-such-alias")

        assert resolved == ""
        assert "no-such-alias" in err


@pytest.mark.django_db
class TestAliasInvalidationOnDelete:
    def setup_method(self):
        from prompt_shadow.store import alias_resolver
        alias_resolver._cache.clear()

    def test_delete_clears_cache_entry(self):
        from django.test import Client

        from prompt_shadow.store import alias_resolver
        from prompt_shadow.store.models import PromptAlias

        PromptAlias.objects.create(alias="cached-alias", prompt_hash="a" * 64)
        alias_resolver._cache["cached-alias"] = ("a" * 64, time.monotonic())

        client = Client()
        response = client.delete("/aliases/cached-alias")
        assert response.status_code == 204
        assert "cached-alias" not in alias_resolver._cache
