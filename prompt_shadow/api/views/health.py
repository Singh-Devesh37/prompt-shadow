from django.db import connection, OperationalError
from rest_framework.decorators import api_view
from rest_framework.request import Request
from rest_framework.response import Response


@api_view(["GET"])
def health(request: Request) -> Response:
    db_ok = _check_db()
    status_code = 200 if db_ok else 503
    return Response(
        {
            "status": "ok" if db_ok else "degraded",
            "checks": {
                "database": "ok" if db_ok else "error",
            },
        },
        status=status_code,
    )


def _check_db() -> bool:
    try:
        connection.ensure_connection()
        return True
    except OperationalError:
        return False
