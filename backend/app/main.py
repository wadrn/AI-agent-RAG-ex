from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import api
from .config import Settings
from .deps import build_deps
from .store import Index

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    index = Index(settings.index_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("正在加载模型；第一次使用本地 embedding 模型时需要先下载")
        app.state.deps = await build_deps(settings, index)
        for problem in app.state.deps.problems:
            logger.warning("%s 没有就绪：%s", problem.source, problem.message)
        yield

    app = FastAPI(
        title="RAG assistant API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api.router)
    return app


app = create_app()
