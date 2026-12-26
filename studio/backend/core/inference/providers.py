# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Static registry of LLM providers, all OpenAI-compatible (/v1/chat/completions, Bearer auth, SSE)."""

import ipaddress
import json
import os
import re
import threading
import time
from contextvars import ContextVar
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

QWENCLOUD_TOKEN_PLAN_BASE_URL = "https://token-plan.maas.qwencloudapi.com/compatible-mode/v1"

PROVIDER_REGISTRY: dict[str, dict[str, Any]] = {
    "github_copilot": {
        "display_name": "GitHub Copilot subscription",
        "base_url": "https://github.com",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": False,
        "supports_tool_calling": False,
        "studio_tools": False,
        "auth_kind": "github_oauth",
        "base_url_editable": False,
        "model_ids_editable": False,
        "notes": "Personal Copilot subscription through the official SDK. Text chat only.",
    },
    "openai_codex": {
        "display_name": "ChatGPT / Codex subscription",
        "base_url": "https://chatgpt.com/backend-api",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_kind": "chatgpt_oauth",
        "base_url_editable": False,
        "model_ids_editable": False,
        "model_list_mode": "curated",
        "notes": "Personal ChatGPT subscription via the Codex Responses endpoint.",
    },
    "openai": {
        "display_name": "OpenAI",
        "api_key_url": "https://platform.openai.com/api-keys",
        "base_url": "https://api.openai.com/v1",
        "model_capabilities": {
            "gpt-3.5-turbo": {"vision": False},
            "gpt-4": {"vision": False},
            "o3-mini": {"vision": False},
        },
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        # OpenAI-run server tools on /v1/responses, cloud base URL only (_stream_openai_responses rechecks).
        "hosted_tools": ("web_search", "code_execution", "image_generation"),
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        # Denylist: new families must appear. Bar is servable on /v1/responses. Feature words match mid-id since OpenAI qualifies variants; bases stay anchored.
        "model_id_denylist": re.compile(
            r"(?:^|-)(?:embedding|tts|whisper|moderation|image|"
            r"transcribe|translate|instruct|sora)\b"
            # Chat Completions only per OpenAI model docs; `-search-api` is the standalone endpoint.
            r"|(?:^|-)(?:audio|realtime)\b"
            r"|(?:^|-)search-(?:preview|api)\b"
            # Needs a data source and a Studio turn sends no tools.
            r"|(?:^|-)deep-research\b"
            r"|^o1-(?:mini|preview)\b"
            # Retired canonical id retained by /v1/models.
            r"|^gpt-5\.3$"
            # `^(?:text|code)-` needs the hyphen, so `codex-mini-latest` stays.
            r"|^(?:babbage|davinci|ada|curie)\b"
            r"|^(?:text|code)-(?:embedding|moderation|search|similarity"
            r"|davinci|curie|babbage|ada|cushman)\b"
            r"|^dall-e\b"
            r"|^computer-use\b"
            # Fine-tunes carry the user's tenant in the id.
            r"|^ft:"
            # Snapshots: modern `-YYYY-MM-DD` and legacy `-MMDD` (`gpt-4-1106-preview`).
            r"|-\d{4}-\d{2}-\d{2}$"
            r"|-\d{4}(?:-preview)?$"
        ),
    },
    "anthropic": {
        "display_name": "Anthropic",
        "api_key_url": "https://platform.claude.com/settings/keys",
        "base_url": "https://api.anthropic.com/v1",
        # No denylist: `-YYYYMMDD` ids are canonical for pre-4.6 Claude models.
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        # Anthropic's own server tools, appended by `_stream_anthropic`.
        "hosted_tools": ("web_search", "web_fetch", "code_execution"),
        "auth_header": "x-api-key",
        "auth_prefix": "",
        "extra_headers": {
            "anthropic-version": "2023-06-01",
        },
        "openai_compatible": False,
        "notes": "Native Anthropic Messages API. Uses x-api-key header and /v1/messages endpoint with SSE translation.",
    },
    "claude_agent": {
        "display_name": "Claude Agent",
        "base_url": "",
        "default_models": ["opus", "fable", "sonnet", "haiku"],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "base_url_editable": False,
        "model_list_mode": "curated",
        "openai_compatible": False,
    },
    "gemini": {
        "display_name": "Google Gemini",
        "api_key_url": "https://aistudio.google.com/apikey",
        # Native Gemini REST, not OpenAI-compatible; translated in `_stream_gemini`.
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        # Gemini grounding (googleSearch, codeExecution) and Nano Banana images, wired in _stream_gemini.
        "hosted_tools": ("web_search", "code_execution", "image_generation"),
        # Native API takes the bare key on `x-goog-api-key`.
        "auth_header": "x-goog-api-key",
        "auth_prefix": "",
        "openai_compatible": False,
        "notes": (
            "Native Gemini API. Translation lives in _stream_gemini. "
            "API key from https://aistudio.google.com/apikey. "
            "See https://ai.google.dev/gemini-api/docs for endpoint shapes."
        ),
        # Shut down and auto-aliased to gemini-3.1-pro-preview; deny the old id so users see one card.
        "model_id_deny_exact": ("gemini-3-pro-preview",),
        "model_id_allowlist": re.compile(r"^(?:gemini|nano-banana)-"),
        "model_id_denylist": re.compile(
            r"(?:^|-)(?:tts|transcribe|embedding|live|native-audio|robotics|computer-use|aqa|omni)(?:-|$)"
            r"|^gemini-(?:1\.\d|2\.0|exp)(?:-|$)"
            r"|-\d{2}-(?:\d{2}|\d{4})$"
        ),
    },
    "deepseek": {
        "display_name": "DeepSeek",
        "api_key_url": "https://platform.deepseek.com/api_keys",
        "base_url": "https://api.deepseek.com/v1",
        # https://api-docs.deepseek.com/guides/vision: deepseek-flash reads images, deepseek-v4-pro is text-only.
        "model_capabilities": {
            "deepseek-flash": {"vision": True},
            "deepseek-v4-pro": {"vision": False},
        },
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "OpenAI-compatible API. deepseek-flash and deepseek-v4-pro take thinking on/off plus reasoning_effort low/high/max.",
    },
    "openrouter": {
        "display_name": "OpenRouter",
        "api_key_url": "https://openrouter.ai/settings/keys",
        "base_url": "https://openrouter.ai/api/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        # The router's universal web plugin (`plugins: [{id: "web"}]`).
        "hosted_tools": ("web_search",),
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "extra_headers": {
            "HTTP-Referer": "https://unsloth.ai",
            "X-Title": "Unsloth Studio",
        },
        "notes": "Unified gateway to 300+ models across all major providers. HTTP-Referer and X-Title headers sent for attribution.",
    },
    "zai": {
        "display_name": "Z.ai",
        "api_key_url": "https://z.ai/manage-apikey/apikey-list",
        "base_url": "https://api.z.ai/api/paas/v4",
        "model_capabilities": {
            "glm-5.3": {"vision": False},
            "glm-5.3-flash": {"vision": True},
            "glm-5.3-flashx": {"vision": True},
            "glm-5.2": {"vision": False},
            "glm-5.1": {"vision": False},
            "glm-5": {"vision": False},
            "glm-4.7": {"vision": False},
            "glm-4.6": {"vision": False},
            "glm-4.5": {"vision": False},
            "glm-4.5-air": {"vision": False},
            "glm-4.7-flash": {"vision": False},
            "glm-4.5-flash": {"vision": False},
            "glm-4.6v-flash": {"vision": True},
        },
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "Z.ai API key. China mainland: use base URL https://open.bigmodel.cn/api/paas/v4",
        "body_omit": ("presence_penalty",),
    },
    "kimi": {
        "display_name": "Kimi",
        "api_key_url": "https://platform.kimi.ai/console/api-keys",
        "base_url": "https://api.moonshot.ai/v1",
        # Docs: https://platform.kimi.ai/docs/models
        # Listing/overview: https://platform.kimi.ai/docs/api/list-models
        #                   https://platform.kimi.ai/docs/api/overview
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        # `$web_search` builtin_function, driven by `_stream_kimi_web_search`.
        "hosted_tools": ("web_search",),
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "Moonshot API key. China: use base URL https://api.moonshot.cn/v1",
        "model_id_allowlist": re.compile(r"^kimi-k\d"),
        "model_id_denylist": re.compile(r"-preview$|^kimi-k2-thinking"),
        # Reasoning models reject custom temperature/top_p; strip both for server defaults.
        "body_omit": ("temperature", "top_p"),
    },
    "mistral": {
        "display_name": "Mistral AI",
        "api_key_url": "https://console.mistral.ai/api-keys",
        "base_url": "https://api.mistral.ai/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "model_id_allowlist": re.compile(
            r"^(codestral-latest|devstral-latest|devstral-medium-latest|"
            r"magistral-medium-latest|ministral-(?:14b|3b|8b)-latest|"
            r"mistral-(?:large|medium|small|tiny)-latest|"
            r"mistral-vibe-cli-latest)$"
        ),
    },
    "minimax": {
        "display_name": "MiniMax",
        "api_key_url": "https://platform.minimax.io/user-center/basic-information/interface-key",
        "base_url": "https://api.minimax.io/v1",
        "model_capabilities": {
            "MiniMax-M3.1-Flash": {"vision": True},
            "MiniMax-M3": {"vision": True},
        },
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "MiniMax API key. China: use base URL https://api.minimaxi.com/v1",
        # /v1/models lists every model on the account, retired M2.x (404) included; keep M3 and up.
        "model_id_allowlist": re.compile(r"^MiniMax-M(?:[3-9]|\d\d)", re.IGNORECASE),
        # Fixed at 1 / 0.95 server-side (https://platform.minimax.io/docs/api-reference/text-openai-api).
        "body_omit": ("temperature", "top_p", "presence_penalty"),
    },
    "xai": {
        "display_name": "xAI",
        "api_key_url": "https://console.x.ai/team/default/api-keys",
        "base_url": "https://api.x.ai/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        # /v1/models also lists image, video and voice models.
        "model_id_denylist": re.compile(r"^grok-(?:imagine|voice)-"),
        # Reasoning models error on it, and every current chat id but one reasons (docs.x.ai chat-completions reference).
        "body_omit": ("presence_penalty",),
        # max_tokens is deprecated there.
        "max_tokens_field": "max_completion_tokens",
        # "Reasoning cannot be disabled" (docs.x.ai reasoning guide).
        "reasoning_effort_values": ("low", "medium", "high", "xhigh"),
    },
    "nvidia": {
        "display_name": "NVIDIA NIM",
        "api_key_url": "https://build.nvidia.com/settings/api-keys",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        # The list has no capability fields, so embedding, guard, OCR and translation models go by name.
        "model_id_denylist": re.compile(
            r"embed|nvclip|rerank|guard|safety|topic-control|jailbreak|parse|riva|translate|gliner"
            r"|reward|detector|deplot|kosmos|fuyu|neva|vila|paligemma|calibration"
        ),
        # Per-model schemas forbid unknown fields (422), and several omit the penalties.
        "body_omit": ("presence_penalty",),
        "max_temperature": 1.0,
    },
    "perplexity": {
        "display_name": "Perplexity",
        "api_key_url": "https://console.perplexity.ai/project/keys",
        # No /v1: the route is /chat/completions on the bare host.
        "base_url": "https://api.perplexity.ai",
        # Its /v1/models lists Agent API ids, not what /chat/completions takes.
        "default_models": ["sonar-pro", "sonar", "sonar-reasoning-pro", "sonar-deep-research"],
        "model_list_mode": "curated",
        "probe_with_chat": True,
        "supports_streaming": True,
        "supports_vision": False,
        # Sonar searches by itself; function calling is not documented for it.
        "supports_tool_calling": False,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "body_omit": ("presence_penalty",),
    },
    "cohere": {
        "display_name": "Cohere",
        "api_key_url": "https://dashboard.cohere.com/api-keys",
        "base_url": "https://api.cohere.ai/compatibility/v1",
        "supports_streaming": True,
        # Image parts are not documented on the compatibility endpoint.
        "supports_vision": False,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        # The compatibility API takes these two only (docs.cohere.com/docs/compatibility-api).
        "reasoning_effort_values": ("none", "high"),
        "reasoning_effort_aliases": {
            "minimal": "high",
            "low": "high",
            "medium": "high",
            "xhigh": "high",
            "max": "high",
        },
    },
    "vercel": {
        "display_name": "Vercel AI Gateway",
        "api_key_url": "https://vercel.com/d?to=%2F%5Bteam%5D%2F%7E%2Fai-gateway%2Fapi-keys",
        "base_url": "https://ai-gateway.vercel.sh/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "reasoning_effort_values": ("none", "minimal", "low", "medium", "high", "xhigh", "max"),
    },
    "azure": {
        "display_name": "Azure OpenAI",
        # The resource's own endpoint, ending in /openai/v1.
        "base_url": "",
        "default_models": [],
        # `model` is the deployment name, which no key-authenticated endpoint lists.
        "probe_with_chat": True,
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        # The deployment name hides the model, and reasoning deployments reject these and max_tokens
        # (learn.microsoft.com/azure/foundry/openai/how-to/reasoning#unsupported-parameters).
        "max_tokens_field": "max_completion_tokens",
        "body_omit": ("temperature", "top_p", "presence_penalty"),
        "reasoning_effort_values": ("none", "minimal", "low", "medium", "high", "xhigh"),
        "hidden": True,
    },
    "bedrock": {
        "display_name": "Amazon Bedrock",
        # The region is part of the host. This route takes a Bedrock API key as a bearer token; it does
        # not serve Claude, Nova or Llama, and has no /models (docs.aws.amazon.com inference-chat-completions).
        "base_url": "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1",
        "default_models": [],
        "probe_with_chat": True,
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "reasoning_effort_values": ("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        "hidden": True,
    },
    # Console is pay as you go, Go a subscription; both translate every text model to /chat/completions.
    "opencode": {
        "display_name": "OpenCode Console",
        "api_key_url": "https://opencode.ai/auth",
        "base_url": "https://opencode.ai/inference/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "extra_headers": {"User-Agent": "unsloth-studio"},
        # Free tier ids only work from the OpenCode client; jev is a decision model.
        "model_id_denylist": re.compile(r"-free$|^big-pickle$|^jev-"),
    },
    "opencode_go": {
        "display_name": "OpenCode Go",
        "api_key_url": "https://opencode.ai/auth",
        # _chat_headers adds the x-opencode-session header Go requires.
        "base_url": "https://opencode.ai/inference/go/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "model_id_denylist": re.compile(r"-free$"),
    },
    "qwen": {
        "display_name": "Qwen",
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "DashScope API key. China mainland: override base URL to https://dashscope.aliyuncs.com/compatible-mode/v1",
    },
    "qwencloud": {
        "display_name": "QwenCloud",
        "api_key_url": "https://home.qwencloud.com/api-keys",
        "base_url": "https://maas.qwencloudapi.com/compatible-mode/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "QwenCloud pay-as-you-go (sk-ws-) or Token Plan (sk-sp-) API key.",
        "model_id_denylist": re.compile(
            r"(?:^|-)(?:realtime|livetranslate|tts|asr|s2s|embedding|rerank|ocr)\b"
            r"|^(?:qwen-audio|qwen-image|wan\d|z-image|cosyvoice|happyhorse|happyoyster|"
            r"tongyi-tingwu|ccai-pro|pre-mock)"
        ),
    },
    "huggingface": {
        "display_name": "Hugging Face",
        "api_key_url": "https://huggingface.co/settings/tokens",
        "base_url": "https://router.huggingface.co/v1",
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": (
            "HF token from huggingface.co/settings/tokens. Uses the "
            "OpenAI-compatible router at /v1/chat/completions; /v1/models "
            "returns the cross-provider chat catalog. See "
            "https://huggingface.co/docs/inference-providers/index."
        ),
        # Remote for live availability; loadModels() keeps defaults visible if the remote call fails.
        "model_list_mode": "remote",
        # Limit to first-party org repos; the raw list is full of community fine-tunes and mirrors.
        "model_id_allowlist": re.compile(
            r"^(openai|deepseek-ai|google|meta-llama|Qwen|moonshotai|mistralai|zai-org)/"
        ),
        "model_id_limit": 15,
    },
    "vllm": {
        "heals_text_tool_calls": True,
        "display_name": "vLLM",
        # User-supplied via provider_base_url; falls back to the payload base_url when the entry has none.
        "base_url": "",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        # Force /v1/chat/completions: vLLM /v1/responses re-templates messages and 400s on strict-alternation templates.
        "notes": "Self-hosted vLLM server. Always routed to /v1/chat/completions.",
        "supports_chat_template_kwargs": True,
        # Surfaced via the frontend's CUSTOM_PROVIDER_PRESETS, not the dropdown.
        "hidden": True,
    },
    "custom": {
        "heals_text_tool_calls": True,
        "display_name": "Custom",
        # User-supplied via provider_base_url.
        "base_url": "",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": (
            "User-supplied OpenAI-compatible server. Routed to "
            "/v1/chat/completions; /models is optional."
        ),
        # A strict gateway 400s on unknown keys; a base_url says nothing about what serves it.
        "body_omit": ("top_k", "min_p", "repetition_penalty"),
        # Surfaced by the frontend's generic Custom option, not the dropdown.
        "hidden": True,
    },
    "ollama": {
        "heals_text_tool_calls": True,
        "display_name": "Ollama",
        "base_url": "http://localhost:11434/v1",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": (
            "Ollama server (local or cloud). OpenAI-compatible "
            "/v1/chat/completions; API key optional (required by Ollama "
            "cloud). Surfaced via CUSTOM_PROVIDER_PRESETS in the frontend."
        ),
        # Ollama's /v1 silently drops these (native /api/chat options); this route is public.
        "body_omit": ("top_k", "min_p", "repetition_penalty"),
        "hidden": True,
    },
    "llama_cpp": {
        "heals_text_tool_calls": True,
        "display_name": "llama.cpp",
        "base_url": "http://localhost:9931/v1",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": (
            "Local llama.cpp server (llama-server). OpenAI-compatible "
            "/v1/chat/completions. Surfaced via CUSTOM_PROVIDER_PRESETS."
        ),
        # llama-server reads chat_template_kwargs when started with --jinja, and ignores it otherwise.
        "supports_chat_template_kwargs": True,
        "hidden": True,
    },
    "unsloth_studio": {
        "display_name": "Remote Unsloth",
        "base_url": "",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "model_list_mode": "remote",
        "notes": (
            "Another Unsloth Studio or Desktop on your LAN or behind HTTPS. Use a full access "
            "sk-unsloth- API key from it; tools, MCP and RAG then run on that instance."
        ),
        "hidden": True,
    },
    "lemonade": {
        "heals_text_tool_calls": True,
        "display_name": "AMD NPU (FastFlowLM)",
        "base_url": "",
        "default_models": [],
        "supports_streaming": True,
        "supports_vision": True,
        "supports_tool_calling": True,
        "studio_tools": True,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "Unsloth-managed Lemonade serving FastFlowLM on the AMD NPU.",
        # FastFlowLM 1.0.3 parses min_p into an integer, so 0.05 arrives as 0.
        "body_omit": ("min_p",),
        "hidden": True,
        "managed": True,
    },
    "typesafe": {
        "display_name": "TypeSafe",
        "base_url": "https://api.typesafe.ai/v1",
        "supports_streaming": False,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "System One decision models. Used by the Decision API, never by chat.",
        "decisions_only": True,
    },
    "liquid": {
        "display_name": "Liquid AI",
        "base_url": "https://api.liquid.ai/decisions/v1",
        "supports_streaming": False,
        "auth_header": "Authorization",
        "auth_prefix": "Bearer ",
        "notes": "System One decision models. Used by the Decision API, never by chat.",
        "decisions_only": True,
    },
}


def get_provider_info(provider_type: str) -> dict[str, Any] | None:
    return PROVIDER_REGISTRY.get(provider_type)


CLAUDE_AGENT_OFF = (
    "Claude Agent is off. Turn it on in Settings > System > Developer mode "
    "(UNSLOTH_CLAUDE_AGENT=1 or 0 overrides that setting)."
)


def claude_agent_enabled() -> bool:
    from utils.claude_agent_settings import claude_agent_setting_enabled
    return claude_agent_setting_enabled()


def claude_agent_available() -> bool:
    return not _managed_account_caller() and claude_agent_enabled()


def provider_default_models(
    provider_type: str, catalog_models: dict[str, list[str]] | None = None
) -> list[str]:
    info = PROVIDER_REGISTRY[provider_type]
    if "default_models" in info:
        return info["default_models"]
    from core.inference.provider_model_snapshot import PROVIDER_MODEL_SNAPSHOT

    models = (catalog_models or {}).get(provider_type) or PROVIDER_MODEL_SNAPSHOT.get(
        provider_type, []
    )
    allowlist = info.get("model_id_allowlist")
    if allowlist is not None:
        models = [m for m in models if allowlist.match(m)]
    deny_exact = info.get("model_id_deny_exact") or ()
    denylist = info.get("model_id_denylist")
    models = [m for m in models if m not in deny_exact and not (denylist and denylist.search(m))]
    limit = info.get("model_id_limit")
    return models[:limit] if limit else models


def get_connectable_provider_info(provider_type: str) -> dict[str, Any] | None:
    info = PROVIDER_REGISTRY.get(provider_type)
    if provider_type == "claude_agent" and not claude_agent_available():
        return None
    return None if info is None or info.get("managed") else info


def answers_decisions_only(provider_type: str | None, api_type: str | None = None) -> bool:
    info = PROVIDER_REGISTRY.get(provider_type) if isinstance(provider_type, str) else None
    return bool(info and info.get("decisions_only")) or (
        provider_type == "custom" and api_type == "systemone"
    )


VERTEX_EXPRESS_BASE_URL = "https://aiplatform.googleapis.com/v1/publishers/google"


def is_vertex_host(host: str | None) -> bool:
    host = (host or "").lower()
    return host == "aiplatform.googleapis.com" or host.endswith("-aiplatform.googleapis.com")


def is_google_gemini_host(host: str | None) -> bool:
    """Hosts that speak native generateContent: the Gemini Developer API and Vertex AI."""
    return (host or "").lower() == "generativelanguage.googleapis.com" or is_vertex_host(host)


def speaks_native_gemini(base_url: str | None) -> bool:
    """Vertex's /endpoints/openapi path is its OpenAI-compatible Chat Completions, not generateContent."""
    parts = urlsplit(base_url or "")
    return is_google_gemini_host(parts.hostname) and "/endpoints/openapi" not in parts.path.lower()


def is_deepseek_api(provider_type: str | None, base_url: str | None) -> bool:
    """The DeepSeek connection, or a custom one pointed at DeepSeek's own API."""
    if provider_type != "custom":
        return provider_type == "deepseek"
    try:
        return (urlsplit(base_url or "").hostname or "").lower() == "api.deepseek.com"
    except ValueError:
        return False


def provider_probes_with_chat(provider_type: str, base_url: str | None = None) -> bool:
    """No usable model list, so a connection check has to send a one-token chat."""
    info = PROVIDER_REGISTRY.get(provider_type) or {}
    if info.get("probe_with_chat"):
        return True
    if provider_type == "qwencloud":
        return base_url == QWENCLOUD_TOKEN_PLAN_BASE_URL
    return provider_type == "gemini" and is_vertex_host(urlsplit(base_url or "").hostname)


def provider_base_url_for_key(provider_type: str, base_url: str, api_key: str) -> str:
    """Select QwenCloud's billing endpoint for the registry default; keep explicit overrides."""
    if (
        provider_type == "qwencloud"
        and api_key
        and api_key.startswith("sk-sp-")
        and base_url.strip().rstrip("/") == PROVIDER_REGISTRY["qwencloud"]["base_url"]
    ):
        return QWENCLOUD_TOKEN_PLAN_BASE_URL
    return base_url


def get_base_url(provider_type: str) -> str | None:
    info = PROVIDER_REGISTRY.get(provider_type)
    return info["base_url"] if info else None


def provider_runs_local_tools(provider_type: str | None) -> bool:
    # isinstance: a list/dict from the body would raise TypeError (500 instead of 400).
    if not isinstance(provider_type, str):
        return False
    info = PROVIDER_REGISTRY.get(provider_type)
    return bool(info and info.get("studio_tools"))


def provider_heals_text_tool_calls(provider_type: str | None) -> bool:
    if not isinstance(provider_type, str):
        return False
    info = PROVIDER_REGISTRY.get(provider_type)
    return bool(info and info.get("heals_text_tool_calls"))


def provider_model_runs_local_tools(provider_type: str | None, model: str | None) -> bool:
    """Gemini image models are excluded: _stream_gemini emits no functionDeclarations for them."""
    if not provider_runs_local_tools(provider_type):
        return False
    if provider_type == "gemini" and isinstance(model, str):
        # Same test _stream_gemini applies, kept in step with it deliberately.
        model_lc = model.lower()
        if "-image" in model_lc or "nano-banana" in model_lc:
            return False
    return True


def provider_hosted_tools(provider_type: str | None) -> frozenset[str]:
    """Provider-run tools (not Unsloth's); empty for self-hosted presets and openai_codex."""
    if not isinstance(provider_type, str):
        return frozenset()
    info = PROVIDER_REGISTRY.get(provider_type)
    return frozenset(info.get("hosted_tools") or ()) if info else frozenset()


# Mirrored on the frontend as _SERVER_SIDE_BUILTIN_TOOL_NAMES.
HOSTED_TOOL_NAMES: frozenset[str] = frozenset(
    name for info in PROVIDER_REGISTRY.values() for name in (info.get("hosted_tools") or ())
)


def is_server_builtin_call(tool_call: Any) -> bool:
    """True for the card of a tool the provider ran itself; a user function of the same name has no marker."""
    function = tool_call.get("function") if isinstance(tool_call, dict) else None
    name = function.get("name") if isinstance(function, dict) else None
    if not isinstance(name, str) or name.lower() not in HOSTED_TOOL_NAMES:
        return False
    args = function.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return False
    if not isinstance(args, dict):
        return False
    google = args.get("google")
    return args.get("_server_tool") is True or (
        isinstance(google, dict) and isinstance(google.get("native_part"), dict)
    )


# If a request names both sides the local tool wins. code_execution has no local
# implementation, so it is never treated as replaced.
LOCAL_STANDINS_FOR_HOSTED_TOOLS: dict[str, frozenset[str]] = {
    "web_search": frozenset({"web_search"}),
    "code_execution": frozenset({"python", "terminal"}),
}


def hosted_only_tools(provider_type: str | None, enabled_tools: Any) -> list[str]:
    """Hosted tools with no local version are forwarded, or they silently vanish while their toggle stays on; code_execution is dropped when its local twin is on."""
    if not isinstance(enabled_tools, list):
        return []
    hosted = provider_hosted_tools(provider_type)
    requested = list(dict.fromkeys(n for n in enabled_tools if isinstance(n, str)))
    requested_set = set(requested)
    return [
        name
        for name in requested
        if name in hosted
        and not (LOCAL_STANDINS_FOR_HOSTED_TOOLS.get(name, frozenset()) & requested_set)
    ]


# Cloud metadata hosts would leak instance credentials. Keep in sync with core/inference/tools.py.
_METADATA_HOST_NAMES = frozenset(
    {
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "metadata.tencentyun.com",
        "instance-data.ec2.internal",
    }
)
# Held parsed so every spelling of the same address matches.
_METADATA_IPS = frozenset(
    ipaddress.ip_address(address)
    for address in (
        "169.254.169.254",
        "169.254.169.252",
        "169.254.170.2",
        "169.254.170.23",
        "fd00:ec2::254",
        "fd20:ce::254",
        "100.100.100.200",
        "100.100.100.110",
        # metadata.tencentyun.com; listed since the resolved-address check reads this set.
        "169.254.0.23",
        "169.254.10.10",
        # Oracle, EKS Pod Identity, Scaleway and Akamai IPv6 metadata; Azure's wire server.
        "fd00:c1::a9fe:a9fe",
        "fd00:ec2::23",
        "fd00:42::42",
        "fd00:a9fe:a9fe::1",
        "168.63.129.16",
    )
)
# Matched as a network so names like 169.254.gateway.example.com are not mistaken.
_METADATA_NETWORK = ipaddress.ip_network("169.254.0.0/16")

# Opt-in via UNSLOTH_STUDIO_BLOCK_PRIVATE_PROVIDER_URLS: refuse provider URLs resolving to non-public addresses; loopback and LAN are the normal case.
_BLOCK_PRIVATE_ENV = "UNSLOTH_STUDIO_BLOCK_PRIVATE_PROVIDER_URLS"

# Named in one place: a managed account meets this refusal from save, send and recipe alike.
MANAGED_PRIVATE_URL_HINT = (
    " The installation owner can allow private and LAN addresses in Settings > Accounts."
)
MANAGED_PUBLIC_ONLY_TEXT = "Managed accounts may only use public-network provider base URLs."


def managed_private_url_hint() -> str:
    """The hint, omitted when the environment lock means the owner cannot act on it either."""
    return "" if os.environ.get(_BLOCK_PRIVATE_ENV) == "1" else MANAGED_PRIVATE_URL_HINT


def managed_public_only_reason() -> str:
    return MANAGED_PUBLIC_ONLY_TEXT + managed_private_url_hint()


# Resolvers accept decimal/octal/hex IPv4 (0xA9FEA9FE) that `ipaddress` reads as names.
_NUMERIC_HOST_PART = re.compile(r"(?:0[xX][0-9a-fA-F]+|[0-9]+)")

# httpx IDNA-splits on these, so http://169。254。169。254/ reaches 169.254.169.254.
_IDNA_DOTS = str.maketrans({"。": ".", "．": ".", "｡": "."})


def _canonical_host(hostname: str) -> str:
    """Return the dotted-quad form of a numeric host, else ``hostname``."""
    parts = hostname.split(".")
    if len(parts) > 4 or not all(_NUMERIC_HOST_PART.fullmatch(part) for part in parts):
        return hostname
    import socket

    try:
        # inet_aton parses every legacy spelling and never touches DNS.
        return socket.inet_ntoa(socket.inet_aton(hostname))
    except OSError:
        return hostname


def _metadata_host(hostname: str) -> bool:
    # Strip the IPv6 scope id: it dials the same host but compares unequal.
    hostname = hostname.translate(_IDNA_DOTS).rstrip(".").split("%")[0]
    hostname = _canonical_host(hostname)
    if hostname in _METADATA_HOST_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    # ::ffff:169.254.169.254 and 2002:a9fe:a9fe:: reach the same service.
    for candidate in (getattr(ip, "ipv4_mapped", None), getattr(ip, "sixtofour", None)):
        if candidate is not None and _metadata_host(candidate.compressed):
            return True
    return ip in _METADATA_IPS or (ip.version == 4 and ip in _METADATA_NETWORK)


# Metadata IP DNS aliases; short timeout (sync blocks async); timeout allowed on default path.
_DNS_TIMEOUT_SECONDS = 0.5
_DNS_CACHE_TTL_SECONDS = 300.0
_DNS_CACHE_MAX_ENTRIES = 512
# Only answers are cached; failures and timeouts are cheap to repeat and wrong to remember.
_dns_cache: dict[str, tuple[float, tuple[str, ...]]] = {}
_dns_cache_lock = threading.Lock()
# Timed-out lookups are abandoned, not cancelled; rotating hostnames would pile threads past the cache, so the in-flight count is capped.
_DNS_MAX_IN_FLIGHT = 32
_dns_in_flight = threading.BoundedSemaphore(_DNS_MAX_IN_FLIGHT)

# Hard-coded destinations, not caller-controlled, so learning their addresses buys nothing.
_REGISTRY_HOSTNAMES = frozenset(
    host
    for host in (
        urlsplit(info["base_url"]).hostname
        for info in PROVIDER_REGISTRY.values()
        if info.get("base_url")
    )
    if host
) | {urlsplit(QWENCLOUD_TOKEN_PLAN_BASE_URL).hostname}


def _public_registry_hostname(host: str) -> bool:
    """A shipped public vendor hostname, usable by a managed account without a lookup."""
    host = (host or "").lower().rstrip(".")
    if host not in _REGISTRY_HOSTNAMES:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        return ipaddress.ip_address(_canonical_host(host)).is_global
    except ValueError:
        return True


def _metadata_address(address: str) -> bool:
    """Resolved addresses match only exact metadata IPs; 169.254/16 is general IPv4 link-local."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    for candidate in (getattr(ip, "ipv4_mapped", None), getattr(ip, "sixtofour", None)):
        if candidate is not None and _metadata_address(candidate.compressed):
            return True
    return ip in _METADATA_IPS


# Kept in step with httpx `_urlparse.encode_host`.
_HOST_SAFE_CHARS = "!$&'()*+,;=" + '"`{}%|\\'


def _transport_host(hostname: str) -> str:
    """Encodes the host the way httpx does (IDNA 2008), so the checked name is the one actually dialled."""
    try:
        # An address is dialled as written; quoting one would corrupt IPv6.
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass
    if hostname.isascii():
        # Match httpx percent-encoding so we resolve the same name it dials.
        return quote(hostname.lower(), safe = _HOST_SAFE_CHARS)
    try:
        import idna
        return idna.encode(hostname.lower()).decode("ascii")
    except Exception:
        # httpx raises InvalidURL for this name, so returning the name as written is as good as any answer.
        return hostname


def _cached_addresses(hostname: str) -> tuple[str, ...] | None:
    """What ``_resolve_host`` already learned about ``hostname``, if anything."""
    now = time.monotonic()
    with _dns_cache_lock:
        cached = _dns_cache.get(_transport_host(hostname))
    return cached[1] if cached is not None and cached[0] > now else None


def _resolve_host(hostname: str, port: int | None, scheme: str) -> tuple[str, ...] | None:
    """One lookup serves both callers, which read None oppositely: metadata passes, private refuses."""
    import socket

    hostname = _transport_host(hostname)
    cached = _cached_addresses(hostname)
    if cached is not None:
        return cached
    now = time.monotonic()

    # Local binding: an abandoned worker may outlive the global; BoundedSemaphore would raise.
    in_flight = _dns_in_flight
    if not in_flight.acquire(timeout = _DNS_TIMEOUT_SECONDS):
        return None

    resolved: list[str] = []
    answered = False

    def _resolve() -> None:
        nonlocal answered
        try:
            infos = socket.getaddrinfo(
                hostname,
                port or (443 if scheme == "https" else 80),
                type = socket.SOCK_STREAM,
            )
        except (OSError, UnicodeError, ValueError):
            return
        finally:
            # Released by the worker, so an abandoned lookup frees its slot only when the resolver does.
            in_flight.release()
        resolved.extend(str(info[4][0]) for info in infos)
        answered = True

    # Daemon thread so a silent resolver cannot block shutdown; timeouts count as lookup failures.
    thread = threading.Thread(target = _resolve, daemon = True)
    thread.start()
    thread.join(_DNS_TIMEOUT_SECONDS)
    if thread.is_alive():
        # Not cached: a deliberately slow server could still answer the transport after the deadline.
        return None
    if not answered:
        # Not cached: one transient SERVFAIL would become minutes of refusal on the opt-in path.
        return None

    addresses = tuple(resolved)
    with _dns_cache_lock:
        if len(_dns_cache) >= _DNS_CACHE_MAX_ENTRIES:
            _dns_cache.clear()
        _dns_cache[hostname] = (now + _DNS_CACHE_TTL_SECONDS, addresses)
    return addresses


def _resolves_to_metadata(hostname: str, port: int | None, scheme: str) -> bool:
    hostname = hostname.translate(_IDNA_DOTS).rstrip(".").split("%")[0]
    if not hostname or hostname in _REGISTRY_HOSTNAMES:
        return False
    try:
        # Literals were already classified by _metadata_host; no lookup needed.
        ipaddress.ip_address(_canonical_host(hostname))
        return False
    except ValueError:
        pass
    return any(
        _metadata_address(address) for address in _resolve_host(hostname, port, scheme) or ()
    )


def _managed_account_caller() -> bool:
    from utils.account_context import is_owner_context
    return not is_owner_context()


def _inference_key_caller() -> bool:
    from utils.account_context import current_account
    from core.inference.load_policy import LoadPolicy, current_load_policy
    return current_account().via_api_key and current_load_policy() is LoadPolicy.NEVER


INFERENCE_KEY_PUBLIC_ONLY_TEXT = (
    "An inference-only API key may only use public-network provider base URLs. Save the "
    "provider in Studio and pass its provider_id, or use a full-access key."
)


# Per request context: only that request's egress is pinned.
_PUBLIC_ONLY_EGRESS: ContextVar[bool] = ContextVar("unsloth_public_only_egress", default = False)


def public_only_egress() -> bool:
    return _PUBLIC_ONLY_EGRESS.get()


def pin_public_egress() -> None:
    _PUBLIC_ONLY_EGRESS.set(True)


def refuse_private_url_for_inference_key(base_url: str) -> bool:
    """For request-chosen URLs only; True means pin the dial too, since a name can rebind after this check."""
    if not _inference_key_caller():
        return False
    try:
        parts = urlsplit(base_url)
        hostname = (parts.hostname or "").rstrip(".")
        port = parts.port
    except ValueError as exc:
        raise ValueError("Provider base URL is malformed.") from exc
    if _public_registry_hostname(hostname) or _managed_private_urls_allowed():
        return False
    _reject_non_public(hostname, port, parts.scheme.lower(), INFERENCE_KEY_PUBLIC_ONLY_TEXT)
    return True


def _managed_private_urls_allowed() -> bool:
    """Imported locally so tests/test_provider_base_url_validation.py can load this module standalone."""
    from utils.managed_provider_url_settings import get_managed_private_provider_urls_allowed
    return get_managed_private_provider_urls_allowed()


_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_LOCAL_NAT64 = ipaddress.ip_network("64:ff9b:1::/48")


def _is_public(ip) -> bool:
    """is_global, judging NAT64 (64:ff9b::/96) by the IPv4 address it carries."""
    if ip.version == 6 and ip in _LOCAL_NAT64:
        return False
    if ip.version == 6 and ip in _NAT64:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF).is_global
    return ip.is_global


def _reject_non_public(hostname: str, port: int | None, scheme: str, reason: str) -> None:
    try:
        addresses = [ipaddress.ip_address(hostname)]
    except ValueError:
        # Reuse the metadata check's cached answer instead of a second bounded lookup.
        resolved = _cached_addresses(hostname)
        if resolved is None:
            # Unbounded fallback: slow resolvers are normal (5s x 2), and here no answer fails closed.
            import socket
            try:
                infos = socket.getaddrinfo(
                    _transport_host(hostname),
                    port or (443 if scheme == "https" else 80),
                    type = socket.SOCK_STREAM,
                )
            except (OSError, UnicodeError) as exc:
                raise ValueError("Provider base URL hostname could not be resolved.") from exc
            resolved = tuple(str(info[4][0]) for info in infos)
        addresses = [ipaddress.ip_address(address.split("%", 1)[0]) for address in resolved]
    if not addresses or any(not _is_public(ip) for ip in addresses):
        raise ValueError(reason)


def public_provider_address(url: str) -> str:
    """Resolved per connection so a name cannot rebind to loopback or the LAN after the cached check."""
    import socket

    parts = urlsplit(url)
    hostname = (parts.hostname or "").rstrip(".")
    if not hostname:
        raise ValueError("Provider URL must contain a hostname.")
    reason = managed_public_only_reason()
    try:
        addresses = [ipaddress.ip_address(_canonical_host(hostname))]
    except ValueError:
        try:
            infos = socket.getaddrinfo(
                _transport_host(hostname),
                parts.port or (443 if parts.scheme == "https" else 80),
                type = socket.SOCK_STREAM,
            )
        except (OSError, UnicodeError) as exc:
            raise ValueError("Provider base URL hostname could not be resolved.") from exc
        addresses = [ipaddress.ip_address(str(info[4][0]).split("%", 1)[0]) for info in infos]
    if not addresses or any(not _is_public(ip) for ip in addresses):
        raise ValueError(reason)
    return str(addresses[0])


METADATA_REFUSED_REASON = "Cloud metadata endpoints cannot be used as a provider base URL."


def provider_address_excluding_metadata(url: str) -> str:
    """Re-resolves, returns one address, refuses only metadata IPs (callers allowed private addresses), since a name may later answer 169.254.169.254."""
    import socket

    parts = urlsplit(url)
    hostname = (parts.hostname or "").rstrip(".")
    if not hostname:
        raise ValueError("Provider URL must contain a hostname.")
    literal = True
    try:
        addresses = [ipaddress.ip_address(_canonical_host(hostname))]
    except ValueError:
        literal = False
        try:
            infos = socket.getaddrinfo(
                _transport_host(hostname),
                parts.port or (443 if parts.scheme == "https" else 80),
                type = socket.SOCK_STREAM,
            )
        except (OSError, UnicodeError) as exc:
            raise ValueError("Provider base URL hostname could not be resolved.") from exc
        addresses = [ipaddress.ip_address(str(info[4][0]).split("%", 1)[0]) for info in infos]
    if not addresses:
        raise ValueError("Provider base URL hostname could not be resolved.")
    # Same split as the validator, so a saved URL dials: literals refuse all of 169.254.0.0/16; DNS answers get the narrower metadata-address check.
    refuses = _metadata_host if literal else _metadata_address
    if any(refuses(str(ip)) for ip in addresses):
        raise ValueError(METADATA_REFUSED_REASON)
    return str(addresses[0])


# The client appends these itself, so a pasted full endpoint would request /chat/completions/models.
_PASTED_ENDPOINT_PATH = re.compile(
    r"/(?:chat/completions|completions|responses|messages|models)$", re.IGNORECASE
)


def validate_provider_base_url(base_url: str) -> str:
    """Return a normalized provider base URL, or raise ``ValueError``.

    The backend issues outbound requests to this URL with the caller's decrypted
    API key attached, so it is caller-controlled server-side egress. Only shapes
    that can never be a real provider endpoint are refused: a non-http(s) scheme,
    control characters, a missing host, and cloud metadata services. Plain http,
    loopback, LAN hosts, odd ports, query strings and basic-auth userinfo all
    stay valid -- Ollama, llama.cpp, vLLM and custom gateways rely on them. A
    caller-supplied hostname is resolved far enough to apply the metadata block
    to DNS aliases of it; rejecting other private addresses stays opt-in for the
    owner, and is on for a managed account until the owner turns it off for the
    installation (``utils.managed_provider_url_settings``), which is how a team
    sharing one LAN model server gets to use it from more than one account.

    Normalization is strip, trailing-slash removal and dropping a pasted endpoint
    path such as ``/chat/completions``, so validating an already-validated URL
    returns it unchanged.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Provider base URL is required.")

    raw = base_url.strip()
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in raw) or "\\" in raw:
        raise ValueError("Provider base URL contains invalid characters.")

    try:
        parts = urlsplit(raw)
        port = parts.port
        hostname = parts.hostname
    except ValueError as exc:
        raise ValueError("Provider base URL is malformed.") from exc

    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError("Provider base URL must use http or https.")
    # Userinfo stays allowed for gateways behind basic auth; checks read the parsed hostname, so http://api.openai.com@169.254.169.254/ is caught.
    if not hostname:
        raise ValueError("Provider base URL must contain a hostname.")

    hostname = hostname.rstrip(".")
    if _metadata_host(hostname) or _resolves_to_metadata(hostname, port, scheme):
        raise ValueError("Cloud metadata endpoints cannot be used as a provider base URL.")

    if os.environ.get(_BLOCK_PRIVATE_ENV) == "1":
        _reject_non_public(
            hostname,
            port,
            scheme,
            "Provider base URL points at a private address, which is disabled on this "
            f"server ({_BLOCK_PRIVATE_ENV}=1).",
        )
    elif (
        _managed_account_caller()
        and not _public_registry_hostname(hostname)
        and not _managed_private_urls_allowed()
    ):
        # Caller-controlled egress: the owner's loopback and LAN, unless the owner opened them.
        _reject_non_public(hostname, port, scheme, managed_public_only_reason())

    path = parts.path.rstrip("/")
    endpoint = _PASTED_ENDPOINT_PATH.search(path)
    if endpoint:
        raw = urlunsplit(parts._replace(path = path[: endpoint.start()]))
    return raw.rstrip("/")


def list_available_providers(
    include_hidden: bool = False,
    include_oauth: bool = False,
    catalog_models: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Hidden rows need include_hidden (old cached bundles would duplicate presets); OAuth rows are opt-in too (pre-OAuth bundles break); either flag opts in."""
    result = []
    for provider_type, info in PROVIDER_REGISTRY.items():
        if (info.get("hidden") and not include_hidden) or info.get("managed"):
            continue
        if info.get("auth_kind") in ("chatgpt_oauth", "github_oauth") and not (
            include_hidden or include_oauth
        ):
            continue
        turned_off = False
        if provider_type == "claude_agent":
            if _managed_account_caller():
                continue
            turned_off = not claude_agent_enabled()
        result.append(
            {
                "provider_type": provider_type,
                "display_name": info["display_name"],
                "base_url": info["base_url"],
                "default_models": provider_default_models(provider_type, catalog_models),
                "model_capabilities": info.get("model_capabilities", {}),
                "supports_streaming": info["supports_streaming"],
                "supports_vision": info.get("supports_vision", False),
                "supports_tool_calling": info.get("supports_tool_calling", False),
                "supports_studio_tools": bool(info.get("studio_tools")),
                "hidden": bool(info.get("hidden")),
                "model_list_mode": info.get("model_list_mode", "remote"),
                "auth_kind": info.get("auth_kind", "api_key"),
                "api_key_url": info.get("api_key_url"),
                "base_url_editable": info.get("base_url_editable", True),
                "model_ids_editable": info.get("model_ids_editable", True),
                "available_but_off": turned_off,
            }
        )
    return result
