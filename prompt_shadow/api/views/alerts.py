from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import AlertRuleSerializer
from prompt_shadow.store.models import AlertRule


@api_view(["GET", "POST"])
def alerts_view(request: Request) -> Response:
    if request.method == "POST":
        return _create_alert(request)
    return _list_alerts(request)


@api_view(["GET", "DELETE"])
def alert_detail_view(request: Request, alert_id: int) -> Response:
    try:
        rule = AlertRule.objects.get(pk=alert_id)
    except AlertRule.DoesNotExist:
        return Response({"error": "alert rule not found"}, status=status.HTTP_404_NOT_FOUND)

    if request.method == "DELETE":
        rule.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)

    return Response(AlertRuleSerializer(rule).data)


def _create_alert(request: Request) -> Response:
    serializer = AlertRuleSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

    channel = serializer.validated_data.get("channel", "webhook")
    if channel not in ("webhook", "slack"):
        return Response(
            {"error": "channel must be 'webhook' or 'slack'"},
            status=status.HTTP_400_BAD_REQUEST,
        )

    rule = serializer.save()
    return Response(AlertRuleSerializer(rule).data, status=status.HTTP_201_CREATED)


def _list_alerts(request: Request) -> Response:
    candidate_hash = request.query_params.get("candidate_hash", "").strip()
    qs = AlertRule.objects.all()
    if candidate_hash:
        qs = qs.filter(candidate_prompt_hash=candidate_hash)
    return Response(AlertRuleSerializer(qs, many=True).data)
