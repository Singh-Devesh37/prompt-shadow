from django.urls import include, path

urlpatterns = [
    path("", include("prompt_shadow.api.urls")),
]
