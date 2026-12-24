# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.claw.config import _merge


ReasoningEffort = Literal[
    "off", "lowest", "highest", "minimal", "low", "medium", "high", "xhigh", "max"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class TelegramSettings(_Strict):
    enabled: bool = True
    bot_username: str = ""
    owner_user_id: Optional[int] = None
    owner_chat_id: Optional[int] = None


class ChatSettings(_Strict):
    # 9999 is no limit, as in Chat.
    max_tool_calls: int = Field(default = 9999, ge = 1, le = 9999)


class JobsSettings(_Strict):
    max_parallel: int = Field(default = 2, ge = 1, le = 8)
    default_timeout_s: int = Field(default = 3600, ge = 0, le = 7200)


class HeartbeatSettings(_Strict):
    enabled: bool = False
    every_minutes: int = Field(default = 30, ge = 5, le = 1440)
    quiet_start: Optional[str] = Field(default = None, pattern = r"^([01]\d|2[0-3]):[0-5]\d$")
    quiet_end: Optional[str] = Field(default = None, pattern = r"^([01]\d|2[0-3]):[0-5]\d$")
    # None is the agent's own model.
    model: Optional[str] = Field(default = None, max_length = 512)


class NotifySettings(_Strict):
    telegram: bool = True


class ApprovalSettings(_Strict):
    mode: Literal["risky", "all", "never"] = "risky"
    jobs: Literal["ask", "deny"] = "ask"
    heartbeat: Literal["ask", "deny"] = "deny"
    timeout_minutes: int = Field(default = 30, ge = 1, le = 240)


class McpSettings(_Strict):
    chat: list[str] = Field(default_factory = list, max_length = 64)
    jobs: list[str] = Field(default_factory = list, max_length = 64)
    trusted: list[str] = Field(default_factory = list, max_length = 64)


class WebSettings(_Strict):
    chat: bool = True
    jobs: bool = True


class ImageSettings(_Strict):
    model: Optional[str] = Field(default = None, max_length = 512)


class BrowserSettings(_Strict):
    chat: bool = True
    jobs: bool = False


class SkillSettings(_Strict):
    enabled: bool = True


class KnowledgeSettings(_Strict):
    base: Optional[str] = Field(default = None, max_length = 200)


class TrainingSettings(_Strict):
    notify: bool = True


class ClawSettings(_Strict):
    enabled: bool = False
    timezone: str = "UTC"
    model: Optional[str] = Field(default = None, max_length = 512)
    reasoning_effort: Optional[ReasoningEffort] = None
    access: Literal["sandbox", "full"] = "sandbox"
    telegram: TelegramSettings = Field(default_factory = TelegramSettings)
    chat: ChatSettings = Field(default_factory = ChatSettings)
    jobs: JobsSettings = Field(default_factory = JobsSettings)
    heartbeat: HeartbeatSettings = Field(default_factory = HeartbeatSettings)
    notify: NotifySettings = Field(default_factory = NotifySettings)
    approvals: ApprovalSettings = Field(default_factory = ApprovalSettings)
    mcp: McpSettings = Field(default_factory = McpSettings)
    web: WebSettings = Field(default_factory = WebSettings)
    images: ImageSettings = Field(default_factory = ImageSettings)
    browser: BrowserSettings = Field(default_factory = BrowserSettings)
    skills: SkillSettings = Field(default_factory = SkillSettings)
    knowledge: KnowledgeSettings = Field(default_factory = KnowledgeSettings)
    training: TrainingSettings = Field(default_factory = TrainingSettings)

    @field_validator("timezone")
    @classmethod
    def _zone(cls, value: str) -> str:
        from zoneinfo import ZoneInfo
        try:
            ZoneInfo(value)
        except Exception:
            raise ValueError(f"Unknown time zone: {value}") from None
        return value

    @field_validator("model")
    @classmethod
    def _model(cls, value: Optional[str]) -> Optional[str]:
        return (value or "").strip() or None


_READ_ONLY = {"telegram": {"bot_username", "owner_user_id", "owner_chat_id"}}


def view(config: dict) -> dict:
    data = {key: value for key, value in config.items() if key in ClawSettings.model_fields}
    return ClawSettings.model_validate(_known(data)).model_dump()


def apply_patch(config: dict, patch: dict) -> dict:
    for section, fields in _READ_ONLY.items():
        if isinstance(patch.get(section), dict):
            for name in fields:
                if name in patch[section]:
                    raise ValueError(f"{section}.{name} is set by pairing")
    _known_keys(patch, ClawSettings)
    merged = _merge(config, patch)
    validated = ClawSettings.model_validate(_known(merged)).model_dump()
    return _merge(merged, validated)


def _known_keys(
    patch: dict,
    model: type[BaseModel],
    where: str = "",
) -> None:
    for key, value in patch.items():
        field = model.model_fields.get(key)
        if field is None:
            raise ValueError(f"Unknown setting: {where}{key}")
        sub = field.annotation
        if isinstance(value, dict) and isinstance(sub, type) and issubclass(sub, BaseModel):
            _known_keys(value, sub, f"{where}{key}.")


def _known(data: dict) -> dict:
    out: dict[str, Any] = {}
    for key, field in ClawSettings.model_fields.items():
        if key not in data:
            continue
        value = data[key]
        sub = field.annotation
        if isinstance(value, dict) and isinstance(sub, type) and issubclass(sub, BaseModel):
            value = {k: v for k, v in value.items() if k in sub.model_fields}
        out[key] = value
    return out
