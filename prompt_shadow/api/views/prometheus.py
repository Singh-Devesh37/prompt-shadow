from __future__ import annotations

from django.http import HttpResponse


def metrics(request) -> HttpResponse:
    """GET /metrics — Prometheus text format."""
    try:
        from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
        return HttpResponse(generate_latest(), content_type=CONTENT_TYPE_LATEST)
    except ImportError:
        return HttpResponse("# prometheus_client not installed\n", content_type="text/plain")
