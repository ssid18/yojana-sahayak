"""FastAPI entry point. Week 1 exposes only a health check.

Run with uvicorn's factory mode, so importing this module has no side effects:
    uv run uvicorn app.main:create_app --factory
"""

from fastapi import FastAPI

from app.config import Settings, get_settings
from app.logging_config import configure_logging, get_logger


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)
    log = get_logger(__name__)

    app = FastAPI(title=settings.app_name, version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "app": settings.app_name, "env": settings.app_env}

    log.info("app_created", env=settings.app_env)
    return app
