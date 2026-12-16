# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The claw's settings as the Claw window edits them: claw.json without secrets, validated."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra = "forbid")


class TelegramSettings(_Strict):
    enabled: bool = True
    bot_username: str = ""
    owner_user_id: Optional[int] = None
    owner_chat_id: Optional[int] = None


class ChatSettings(_Strict):
    max_tool_calls: int = Field(default = 50, ge = 1, le = 9999)


class JobsSettings(_Strict):
    max_parallel: int = Field(default = 2, ge = 1, le = 8)
    default_timeout_s: int = Field(default = 900, ge = 60, le = 7200)


class HeartbeatSettings(_Strict):
    enabled: bool = False
    every_minutes: int = Field(default = 30, ge = 5, le = 1440)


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


class BrowserSettings(_Strict):
    chat: bool = True
    jobs: bool = False


class ClawSettings(_Strict):
    enabled: bool = False
    timezone: str = "UTC"
    model: Optional[str] = Field(default = None, max_length = 512)
    access: Literal["sandbox", "full"] = "sandbox"
    telegram: TelegramSettings = Field(default_factory = TelegramSettings)
    chat: ChatSettings = Field(default_factory = ChatSettings)
    jobs: JobsSettings = Field(default_factory = JobsSettings)
    heartbeat: HeartbeatSettings = Field(default_factory = HeartbeatSettings)
    notify: NotifySettings = Field(default_factory = NotifySettings)
    approvals: ApprovalSettings = Field(default_factory = ApprovalSettings)
    mcp: McpSettings = Field(default_factory = McpSettings)
    browser: BrowserSettings = Field(default_factory = BrowserSettings)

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


# Owner fields the window shows but changes only through pairing.
_READ_ONLY = {"telegram": {"bot_username", "owner_user_id", "owner_chat_id"}}


def view(config: dict) -> dict:
    """claw.json as the window sees it: the settings, no endpoint, no secret."""
    data = {key: value for key, value in config.items() if key in ClawSettings.model_fields}
    return ClawSettings.model_validate(_known(data)).model_dump()


def apply_patch(config: dict, patch: dict) -> dict:
    """claw.json with `patch` merged in and validated; raises pydantic.ValidationError."""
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
    """A patch names only settings that exist."""
    for key, value in patch.items():
        field = model.model_fields.get(key)
        if field is None:
            raise ValueError(f"Unknown setting: {where}{key}")
        sub = field.annotation
        if isinstance(value, dict) and isinstance(sub, type) and issubclass(sub, BaseModel):
            _known_keys(value, sub, f"{where}{key}.")


def _known(data: dict) -> dict:
    """Only the fields ClawSettings knows (claw.json may carry others, such as api_base)."""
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


def _merge(base: dict, patch: dict) -> dict:
    out = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out
