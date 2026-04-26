from __future__ import annotations

from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework import status

from prompt_shadow.api.serializers import PromptAliasSerializer
from prompt_shadow.interceptor.prompt_substitution import hash_prompt
from prompt_shadow.store.alias_resolver import ALIAS_RE, invalidate_alias_cache


@api_view(["GET", "POST"])
def aliases_view(request: Request) -> Response:
    if request.method == "GET":
        return _list_aliases(request)
    return _create_alias(request)


@api_view(["DELETE"])
def alias_detail_view(request: Request, alias: str) -> Response:
    return _delete_alias(request, alias)


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

def _list_aliases(request: Request) -> Response:
    """GET /aliases — list all registered aliases."""
    from prompt_shadow.store.models import PromptAlias

    aliases = PromptAlias.objects.all()
    return Response(PromptAliasSerializer(aliases, many=True).data)


def _create_alias(request: Request) -> Response:
    """POST /aliases

    Body: {"alias": "support-v3", "prompt": "<full prompt text>", "description": "..."}

    Computes SHA-256 hash of the prompt internally; hash is never required from caller.
    Multiple aliases can point to the same hash.
    """
    from prompt_shadow.store.models import PromptAlias

    alias_name: str = (request.data.get("alias") or "").strip()
    prompt_text: str = (request.data.get("prompt") or "").strip()
    description: str = (request.data.get("description") or "").strip()

    if not alias_name:
        return Response({"error": "alias is required"}, status=status.HTTP_400_BAD_REQUEST)
    if not prompt_text:
        return Response({"error": "prompt is required"}, status=status.HTTP_400_BAD_REQUEST)
    if not ALIAS_RE.match(alias_name):
        return Response(
            {"error": "alias must be lowercase alphanumeric words separated by hyphens (e.g. 'support-v3')"},
            status=status.HTTP_400_BAD_REQUEST,
        )

    prompt_hash = hash_prompt(prompt_text)

    if PromptAlias.objects.filter(alias=alias_name).exists():
        return Response(
            {"error": f"alias '{alias_name}' already exists"},
            status=status.HTTP_409_CONFLICT,
        )

    obj = PromptAlias.objects.create(
        alias=alias_name,
        prompt_hash=prompt_hash,
        description=description,
    )
    return Response(PromptAliasSerializer(obj).data, status=status.HTTP_201_CREATED)


def _delete_alias(request: Request, alias: str) -> Response:
    """DELETE /aliases/<alias>

    Removes the alias mapping. The prompt hash and all shadow pairs are untouched.
    """
    from prompt_shadow.store.models import PromptAlias

    try:
        obj = PromptAlias.objects.get(alias=alias)
    except PromptAlias.DoesNotExist:
        return Response(
            {"error": f"alias '{alias}' not registered"},
            status=status.HTTP_404_NOT_FOUND,
        )

    obj.delete()
    invalidate_alias_cache(alias)
    return Response(status=status.HTTP_204_NO_CONTENT)
