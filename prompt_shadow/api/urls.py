from django.urls import path

from prompt_shadow.api.views.alerts import alert_detail_view, alerts_view
from prompt_shadow.api.views.aliases import alias_detail_view, aliases_view
from prompt_shadow.api.views.candidates import candidate_pause, candidate_resume, candidate_status
from prompt_shadow.api.views.deploy_ready import deploy_ready
from prompt_shadow.api.views.drift import drift
from prompt_shadow.api.views.export import export_view
from prompt_shadow.api.views.health import health
from prompt_shadow.api.views.regression_summary import regression_summary
from prompt_shadow.api.views.summary import summary
from prompt_shadow.api.views.divergence import divergence
from prompt_shadow.api.views.cost_projection import cost_projection
from prompt_shadow.api.views.pairs import pair_detail, pairs_list
from prompt_shadow.api.views.sessions import session_pairs
from prompt_shadow.api.views.format_regressions import format_regressions
from prompt_shadow.api.views.prometheus import metrics

urlpatterns = [
    path("health", health, name="health"),
    path("aliases", aliases_view, name="aliases"),
    path("aliases/<str:alias>", alias_detail_view, name="alias_detail"),
    path("alerts", alerts_view, name="alerts"),
    path("alerts/<int:alert_id>", alert_detail_view, name="alert_detail"),
    path("candidates/<str:candidate_hash>/status", candidate_status, name="candidate_status"),
    path("candidates/<str:candidate_hash>/pause", candidate_pause, name="candidate_pause"),
    path("candidates/<str:candidate_hash>/resume", candidate_resume, name="candidate_resume"),
    path("deploy-ready", deploy_ready, name="deploy_ready"),
    path("drift", drift, name="drift"),
    path("export", export_view, name="export"),
    path("regression-summary", regression_summary, name="regression_summary"),
    path("summary", summary, name="summary"),
    path("divergence", divergence, name="divergence"),
    path("cost-projection", cost_projection, name="cost_projection"),
    path("pairs", pairs_list, name="pairs_list"),
    path("pairs/<str:pair_id>", pair_detail, name="pair_detail"),
    path("sessions/<str:session_id>/pairs", session_pairs, name="session_pairs"),
    path("format-regressions", format_regressions, name="format_regressions"),
    path("metrics", metrics, name="prometheus_metrics"),
]
