from __future__ import annotations

from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

from docqa.config import settings
from docqa.logging_config import logger
from docqa.api.routes import router


def create_app() -> FastAPI:
    app = FastAPI(title="docqa", version="0.1.0")
    app.include_router(router)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    if settings.metrics_enabled:

        @app.get("/metrics")
        def metrics() -> Response:
            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.on_event("startup")
    def on_startup() -> None:
        logger.info("app_started", env=settings.app_env)

    return app


app = create_app()
