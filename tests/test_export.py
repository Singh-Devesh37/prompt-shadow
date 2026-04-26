from __future__ import annotations

import uuid
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from django.test import Client

from prompt_shadow.interceptor.prompt_substitution import hash_prompt

CANDIDATE_HASH = hash_prompt("You are an export-test candidate prompt.")
PROD_HASH = hash_prompt("You are the production prompt for export tests.")
DATASET_ID = "dataset-abc-123"


@pytest.fixture
def client():
    return Client()


@pytest.fixture
def pair_factory(db):
    from prompt_shadow.store.models import ShadowPair

    def _make(**overrides):
        defaults = dict(
            id=uuid.uuid4(),
            production_prompt_hash=PROD_HASH,
            candidate_prompt_hash=CANDIDATE_HASH,
            request_payload={
                "messages": [
                    {"role": "system", "content": "You are a helpful agent."},
                    {"role": "user", "content": "What is the refund policy?"},
                ],
                "model": "gpt-4o",
            },
            production_response={"content": "Refunds take 3-5 days.", "finish_reason": "stop"},
            shadow_response={"content": "Your refund arrives in 3-5 business days.", "finish_reason": "stop"},
        )
        defaults.update(overrides)
        return ShadowPair.objects.create(**defaults)

    return _make


@pytest.fixture
def score_factory(db):
    from prompt_shadow.store.models import ComparisonScore

    def _make(pair, scorer_name="bertscore", score=0.92, metadata=None):
        return ComparisonScore.objects.create(
            pair=pair,
            scorer_name=scorer_name,
            score=Decimal(str(score)),
            metadata=metadata or {},
        )

    return _make


def _ok_response():
    mock = MagicMock()
    mock.raise_for_status.return_value = None
    mock.status_code = 200
    return mock


# ---------------------------------------------------------------------------
# Unit: BraintrustExporter.format_row
# ---------------------------------------------------------------------------

class TestBraintrustExporter:
    def _make_pair(self):
        pair = MagicMock()
        pair.id = uuid.uuid4()
        pair.request_payload = {
            "messages": [
                {"role": "system", "content": "You are a helpful agent."},
                {"role": "user", "content": "What is the refund policy?"},
            ]
        }
        pair.production_response = {"content": "Refunds take 3 days."}
        pair.shadow_response = {"content": "Your refund is in 3 days."}
        pair.candidate_prompt_hash = CANDIDATE_HASH
        pair.session_id = None
        pair.created_at = None
        return pair

    def _make_score(self, name="bertscore", score=0.92):
        s = MagicMock()
        s.scorer_name = name
        s.score = Decimal(str(score))
        return s

    def test_format_row_structure(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        pair = self._make_pair()
        row = exp.format_row(pair, [self._make_score()])
        assert "input" in row
        assert "expected" in row
        assert "output" in row
        assert "scores" in row
        assert "metadata" in row

    def test_format_row_input_is_last_user_message(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        pair = self._make_pair()
        row = exp.format_row(pair, [])
        assert row["input"]["user_query"] == "What is the refund policy?"

    def test_format_row_expected_is_production_content(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        row = exp.format_row(self._make_pair(), [])
        assert row["expected"] == "Refunds take 3 days."

    def test_format_row_output_is_shadow_content(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        row = exp.format_row(self._make_pair(), [])
        assert row["output"] == "Your refund is in 3 days."

    def test_format_row_scores_dict(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        scores = [self._make_score("bertscore", 0.92), self._make_score("nli_contradiction", 0.10)]
        row = exp.format_row(self._make_pair(), scores)
        assert row["scores"] == {"bertscore": pytest.approx(0.92), "nli_contradiction": pytest.approx(0.10)}

    def test_format_row_metadata_has_pair_id(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        pair = self._make_pair()
        row = exp.format_row(pair, [])
        assert row["metadata"]["pair_id"] == str(pair.id)

    def test_push_posts_to_correct_url(self):
        from prompt_shadow.export.braintrust import BraintrustExporter, _API_BASE
        exp = BraintrustExporter(api_key="test-key")
        rows = [{"input": {}, "expected": "", "output": "", "scores": {}, "metadata": {}}]
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            result = exp.push(rows, DATASET_ID)
        url, = [call.args[0] for call in mock_post.call_args_list]
        assert f"/v1/dataset/{DATASET_ID}/insert" in url
        assert result.pushed_count == 1
        assert result.failed_count == 0

    def test_push_sends_events_key(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        rows = [{"x": 1}]
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            exp.push(rows, DATASET_ID)
        _, kwargs = mock_post.call_args
        assert "events" in kwargs["json"]
        assert kwargs["json"]["events"] == rows

    def test_push_includes_bearer_token(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="my-secret-key")
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            exp.push([{}], DATASET_ID)
        _, kwargs = mock_post.call_args
        assert kwargs["headers"]["Authorization"] == "Bearer my-secret-key"

    def test_push_returns_export_url(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        with patch("httpx.post", return_value=_ok_response()):
            result = exp.push([{}], DATASET_ID)
        assert DATASET_ID in result.export_url

    def test_push_failure_swallowed_returns_failed_count(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        exp = BraintrustExporter(api_key="test-key")
        rows = [{}] * 5
        with patch("httpx.post", side_effect=Exception("network error")):
            result = exp.push(rows, DATASET_ID)
        assert result.pushed_count == 0
        assert result.failed_count == 5
        assert result.export_url is None

    def test_push_http_error_swallowed(self):
        from prompt_shadow.export.braintrust import BraintrustExporter
        import httpx
        exp = BraintrustExporter(api_key="test-key")
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "403", request=MagicMock(), response=MagicMock()
        )
        rows = [{}] * 3
        with patch("httpx.post", return_value=mock_resp):
            result = exp.push(rows, DATASET_ID)
        assert result.failed_count == 3


# ---------------------------------------------------------------------------
# Unit: LangSmithExporter.format_row
# ---------------------------------------------------------------------------

class TestLangSmithExporter:
    def _make_pair(self):
        pair = MagicMock()
        pair.id = uuid.uuid4()
        pair.request_payload = {"messages": [{"role": "user", "content": "Hello"}]}
        pair.production_response = {"content": "Hi there!"}
        pair.shadow_response = {"content": "Hello! How can I help?"}
        pair.candidate_prompt_hash = CANDIDATE_HASH
        pair.session_id = "session-abc"
        return pair

    def _make_score(self, name="bertscore", score=0.92, metadata=None):
        s = MagicMock()
        s.scorer_name = name
        s.score = Decimal(str(score))
        s.metadata = metadata or {}
        return s

    def test_format_row_input_is_messages_array(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="test-key")
        pair = self._make_pair()
        row = exp.format_row(pair, [])
        assert row["input"]["messages"] == [{"role": "user", "content": "Hello"}]

    def test_format_row_output_is_shadow_content(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="test-key")
        row = exp.format_row(self._make_pair(), [])
        assert row["output"]["response"] == "Hello! How can I help?"

    def test_format_row_expected_output_is_production(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="test-key")
        row = exp.format_row(self._make_pair(), [])
        assert row["expected_output"]["response"] == "Hi there!"

    def test_format_row_metadata_includes_scorers(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="test-key")
        scores = [self._make_score("bertscore", 0.91, {"f1": 0.91})]
        row = exp.format_row(self._make_pair(), scores)
        assert "scorers" in row["metadata"]
        assert "bertscore" in row["metadata"]["scorers"]
        assert row["metadata"]["scorers"]["bertscore"]["score"] == pytest.approx(0.91)

    def test_push_posts_to_bulk_endpoint(self):
        from prompt_shadow.export.langsmith import LangSmithExporter, _DEFAULT_ENDPOINT
        exp = LangSmithExporter(api_key="test-key")
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            exp.push([{}], DATASET_ID)
        url = mock_post.call_args.args[0]
        assert "/api/v1/examples/bulk" in url

    def test_push_injects_dataset_id_into_each_example(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="test-key")
        rows = [{"input": {}, "output": {}}]
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            exp.push(rows, DATASET_ID)
        sent = mock_post.call_args.kwargs["json"]
        assert sent[0]["dataset_id"] == DATASET_ID

    def test_push_uses_api_key_header(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="lsv2-secret")
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            exp.push([{}], DATASET_ID)
        headers = mock_post.call_args.kwargs["headers"]
        assert headers["x-api-key"] == "lsv2-secret"

    def test_push_custom_endpoint(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="key", endpoint="https://my-langsmith.internal")
        with patch("httpx.post", return_value=_ok_response()) as mock_post:
            exp.push([{}], DATASET_ID)
        url = mock_post.call_args.args[0]
        assert "my-langsmith.internal" in url

    def test_push_failure_returns_failed_count(self):
        from prompt_shadow.export.langsmith import LangSmithExporter
        exp = LangSmithExporter(api_key="test-key")
        rows = [{}] * 4
        with patch("httpx.post", side_effect=Exception("timeout")):
            result = exp.push(rows, DATASET_ID)
        assert result.pushed_count == 0
        assert result.failed_count == 4


# ---------------------------------------------------------------------------
# Unit: BaseExporter.run — no pairs → zero result without pushing
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_run_with_no_pairs_returns_zero_result():
    from prompt_shadow.export.braintrust import BraintrustExporter
    exp = BraintrustExporter(api_key="test-key")
    with patch.object(exp, "push") as mock_push:
        result = exp.run(CANDIDATE_HASH, DATASET_ID, limit=200)
    mock_push.assert_not_called()
    assert result.pushed_count == 0
    assert result.failed_count == 0
    assert result.export_url is None


# ---------------------------------------------------------------------------
# Unit: limit enforcement in fetch_rows
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_fetch_rows_respects_limit(pair_factory):
    from prompt_shadow.export.braintrust import BraintrustExporter
    for _ in range(10):
        pair_factory()
    exp = BraintrustExporter(api_key="test-key")
    rows = exp.fetch_rows(CANDIDATE_HASH, limit=3)
    assert len(rows) == 3


@pytest.mark.django_db
def test_fetch_rows_includes_scores(pair_factory, score_factory):
    from prompt_shadow.export.braintrust import BraintrustExporter
    pair = pair_factory()
    score_factory(pair, "bertscore", 0.90)
    score_factory(pair, "nli_contradiction", 0.05)
    exp = BraintrustExporter(api_key="test-key")
    rows = exp.fetch_rows(CANDIDATE_HASH, limit=10)
    assert len(rows) == 1
    assert "bertscore" in rows[0]["scores"]
    assert "nli_contradiction" in rows[0]["scores"]


# ---------------------------------------------------------------------------
# API: POST /export — validation
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_export_missing_candidate_hash(client):
    resp = client.post("/export", data={"platform": "braintrust", "dataset_id": DATASET_ID},
                       content_type="application/json")
    assert resp.status_code == 400
    assert "candidate_hash" in resp.json()["error"]


@pytest.mark.django_db
def test_export_invalid_platform(client):
    resp = client.post(
        "/export",
        data={"candidate_hash": CANDIDATE_HASH, "platform": "openai", "dataset_id": DATASET_ID},
        content_type="application/json",
    )
    assert resp.status_code == 400
    assert "platform" in resp.json()["error"]


@pytest.mark.django_db
def test_export_missing_dataset_id(client):
    resp = client.post(
        "/export",
        data={"candidate_hash": CANDIDATE_HASH, "platform": "braintrust"},
        content_type="application/json",
    )
    assert resp.status_code == 400
    assert "dataset_id" in resp.json()["error"]


@pytest.mark.django_db
def test_export_invalid_limit_type(client):
    resp = client.post(
        "/export",
        data={"candidate_hash": CANDIDATE_HASH, "platform": "braintrust",
              "dataset_id": DATASET_ID, "limit": "many"},
        content_type="application/json",
    )
    assert resp.status_code == 400


@pytest.mark.django_db
def test_export_unknown_alias(client):
    resp = client.post(
        "/export",
        data={"candidate_hash": "not-an-alias", "platform": "braintrust", "dataset_id": DATASET_ID},
        content_type="application/json",
    )
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# API: POST /export — braintrust success
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_export_braintrust_success(client, pair_factory, score_factory):
    pair = pair_factory()
    score_factory(pair, "bertscore", 0.92)

    with patch("httpx.post", return_value=_ok_response()):
        resp = client.post(
            "/export",
            data={"candidate_hash": CANDIDATE_HASH, "platform": "braintrust", "dataset_id": DATASET_ID},
            content_type="application/json",
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["pushed_count"] == 1
    assert data["failed_count"] == 0
    assert DATASET_ID in data["export_url"]


@pytest.mark.django_db
def test_export_braintrust_platform_down(client, pair_factory):
    pair_factory()
    with patch("httpx.post", side_effect=Exception("connection refused")):
        resp = client.post(
            "/export",
            data={"candidate_hash": CANDIDATE_HASH, "platform": "braintrust", "dataset_id": DATASET_ID},
            content_type="application/json",
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pushed_count"] == 0
    assert data["failed_count"] == 1
    assert data["export_url"] is None


# ---------------------------------------------------------------------------
# API: POST /export — langsmith success
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_export_langsmith_success(client, pair_factory):
    pair_factory()
    with patch("httpx.post", return_value=_ok_response()):
        resp = client.post(
            "/export",
            data={"candidate_hash": CANDIDATE_HASH, "platform": "langsmith", "dataset_id": DATASET_ID},
            content_type="application/json",
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pushed_count"] == 1
    assert data["failed_count"] == 0


# ---------------------------------------------------------------------------
# API: limit clipping
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_export_limit_clipped_to_max(client, pair_factory):
    from prompt_shadow.export.braintrust import BraintrustExporter
    for _ in range(5):
        pair_factory()
    with (
        patch("httpx.post", return_value=_ok_response()),
        patch.object(BraintrustExporter, "fetch_rows", return_value=[]) as mock_fetch,
    ):
        client.post(
            "/export",
            data={"candidate_hash": CANDIDATE_HASH, "platform": "braintrust",
                  "dataset_id": DATASET_ID, "limit": 9999},
            content_type="application/json",
        )
    mock_fetch.assert_called_once_with(CANDIDATE_HASH, 500)


@pytest.mark.django_db
def test_export_limit_clipped_to_min(client, pair_factory):
    from prompt_shadow.export.braintrust import BraintrustExporter
    pair_factory()
    with (
        patch("httpx.post", return_value=_ok_response()),
        patch.object(BraintrustExporter, "fetch_rows", return_value=[]) as mock_fetch,
    ):
        client.post(
            "/export",
            data={"candidate_hash": CANDIDATE_HASH, "platform": "braintrust",
                  "dataset_id": DATASET_ID, "limit": -5},
            content_type="application/json",
        )
    mock_fetch.assert_called_once_with(CANDIDATE_HASH, 1)


# ---------------------------------------------------------------------------
# API: alias resolution
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_export_resolves_alias(client, pair_factory):
    from prompt_shadow.store.models import PromptAlias
    PromptAlias.objects.create(alias="export-test-v1", prompt_hash=CANDIDATE_HASH)
    pair_factory()
    with patch("httpx.post", return_value=_ok_response()):
        resp = client.post(
            "/export",
            data={"candidate_hash": "export-test-v1", "platform": "braintrust", "dataset_id": DATASET_ID},
            content_type="application/json",
        )
    assert resp.status_code == 200
    assert resp.json()["pushed_count"] == 1
