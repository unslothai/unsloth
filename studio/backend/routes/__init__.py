# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""API Routes"""

from routes.training import router as training_router
from routes.models import router as models_router
from routes.inference import router as inference_router
from routes.inference import studio_router as inference_studio_router
from routes.video import router as video_router
from routes.video import openai_router as video_openai_router
from routes.datasets import router as datasets_router
from routes.auth import router as auth_router
from routes.data_recipe import router as data_recipe_router
from routes.benchmark import router as benchmark_router
from routes.export import router as export_router
from routes.training_history import router as training_history_router
from routes.chat_history import router as chat_history_router
from routes.chat_export import router as chat_export_router
from routes.external_import import router as external_import_router
from routes.providers import router as providers_router

from routes.openai_codex_auth import router as openai_codex_auth_router
from routes.mcp_agent_apps import router as mcp_agent_apps_router
from routes.mcp_servers import router as mcp_servers_router
from routes.mcp_servers import public_router as mcp_servers_public_router
from routes.skills import router as skills_router
from routes.computer_use import router as computer_use_router
from routes.rag import router as rag_router
from routes.research_runs import router as research_runs_router
from routes.chat_generation_runs import router as chat_generation_runs_router
from routes.youtube import router as youtube_router
from routes.openai_fine_tuning import router as openai_fine_tuning_router
from routes.benchmarks import router as benchmarks_router

__all__ = [
    "training_router",
    "models_router",
    "inference_router",
    "inference_studio_router",
    "video_router",
    "video_openai_router",
    "datasets_router",
    "auth_router",
    "data_recipe_router",
    "benchmark_router",
    "export_router",
    "training_history_router",
    "chat_history_router",
    "chat_export_router",
    "external_import_router",
    "providers_router",
    "openai_codex_auth_router",
    "mcp_agent_apps_router",
    "mcp_servers_router",
    "mcp_servers_public_router",
    "skills_router",
    "computer_use_router",
    "rag_router",
    "research_runs_router",
    "chat_generation_runs_router",
    "youtube_router",
    "openai_fine_tuning_router",
    "benchmarks_router",
]

# Bind the re-export so the import-hoist verifier counts it as used.
_ = (
    rag_router,
    video_router,
    video_openai_router,
    research_runs_router,
    chat_generation_runs_router,
    youtube_router,
    openai_fine_tuning_router,
    benchmarks_router,
)
