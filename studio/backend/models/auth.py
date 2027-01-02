# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from typing import Literal, Optional

from pydantic import Field, StrictBool, field_validator, model_validator

from auth.storage import (
    KEY_MODELS_NEED_INFERENCE,
    MIN_PASSWORD_LENGTH,
    normalize_denied_permissions,
    normalize_key_models,
    normalize_model_allowlist,
    validate_account_username,
)
from utils.lazy_model import BaseModel


class AuthLoginRequest(BaseModel):
    """Login payload: username/password to obtain a JWT."""

    username: str = Field(..., description = "Username")
    password: str = Field(..., description = "Password")


class DesktopLoginRequest(BaseModel):
    """Desktop-only local secret exchange payload."""

    secret: str = Field(..., description = "Desktop local auth secret")


class DesktopPathKeyResponse(BaseModel):
    """The key a Desktop app signs its file and folder grants with."""

    key: str = Field(..., description = "URL-safe base64 key, valid while this server runs")


class RefreshTokenRequest(BaseModel):
    """Refresh token payload to obtain new access + refresh tokens."""

    refresh_token: str = Field(..., description = "Refresh token from a previous login or refresh")


class ProxyLoginRequest(BaseModel):
    username: str = Field(..., description = "Account shown on the sign-in button")


class SessionResponse(BaseModel):
    id: str
    desktop: bool = Field(..., description = "The desktop app on the computer running Unsloth")
    browser: Optional[str] = None
    system: Optional[str] = None
    signed_in_at: Optional[str] = None
    last_used_at: Optional[str] = None
    current: bool


class SessionListResponse(BaseModel):
    sessions: list[SessionResponse]


class SignOutOthersResponse(BaseModel):
    signed_out: int


class AuthStatusResponse(BaseModel):
    """Indicate whether the seeded admin auth flow is ready."""

    proxy_username: Optional[str] = Field(None, description = "Account offered by the trusted proxy")
    initialized: bool = Field(..., description = "True if the auth database contains a login user")
    default_username: str = Field(
        "unsloth",
        description = "Default admin username for first-boot UI prefill.",
    )
    login_mode: str = Field(
        "single",
        description = (
            "'single' when one account exists, so the form posts default_username without asking; "
            "'multi' when a username has to be entered. Never lists accounts."
        ),
    )
    full_access: bool = Field(
        True,
        description = (
            "Legacy pre-login hint: false whenever another account exists, active or not. "
            "Signed-in clients offer Full access only to the installation owner."
        ),
    )
    requires_password_change: bool = Field(
        ...,
        description = "True if the seeded admin must still change the default password",
    )
    bootstrap_deadline_seconds: Optional[int] = Field(
        None,
        description = (
            "Seconds until this instance shuts down for leaving the default password "
            "unchanged, or null when the launch is not time-boxed."
        ),
    )


class DesktopInitialPasswordRequest(BaseModel):
    """Set the seeded admin's first real password from the desktop app."""

    new_password: str = Field(
        ...,
        min_length = MIN_PASSWORD_LENGTH,
        description = f"Replacement password (minimum {MIN_PASSWORD_LENGTH} characters)",
    )


class ChangePasswordRequest(BaseModel):
    """Change the current user's password, typically on first login."""

    current_password: str = Field(
        ...,
        min_length = MIN_PASSWORD_LENGTH,
        description = "Existing password for the authenticated user",
    )
    new_password: str = Field(
        ...,
        min_length = MIN_PASSWORD_LENGTH,
        description = f"Replacement password (minimum {MIN_PASSWORD_LENGTH} characters)",
    )


ApiKeyAccess = Literal["full", "inference", "inference_switch"]


_ALLOWED_MODELS_HELP = (
    "The only models this key may list and use, by the ids /v1/models lists; an alias does not "
    "allow the model behind it. null: every model. []: none. Needs an inference only key"
)


class CreateApiKeyRequest(BaseModel):
    """Request body to create a new API key."""

    name: str = Field(..., description = "Human-readable label for this key")
    expires_in_days: Optional[int] = Field(
        None,
        ge = 1,
        le = 36500,
        description = "Number of days until the key expires (None = never)",
    )
    access: ApiKeyAccess = Field(
        "full",
        description = "inference: only the chat, completions, embeddings and model list endpoints; "
        "no model loads, downloads or settings. inference_switch: inference, and a request may load "
        "another downloaded model by name while Switch model by request is on",
    )
    allowed_models: Optional[list[str]] = Field(None, description = _ALLOWED_MODELS_HELP)

    @field_validator("allowed_models")
    @classmethod
    def validate_allowed_models(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return normalize_key_models(value)

    @model_validator(mode = "after")
    def limit_needs_inference(self):
        if self.allowed_models is not None and self.access == "full":
            raise ValueError(KEY_MODELS_NEED_INFERENCE)
        return self


class UpdateApiKeyRequest(BaseModel):
    access: Optional[ApiKeyAccess] = None
    name: Optional[str] = Field(None, min_length = 1, max_length = 128)
    allowed_models: Optional[list[str]] = Field(None, description = _ALLOWED_MODELS_HELP)

    @field_validator("allowed_models")
    @classmethod
    def validate_allowed_models(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return normalize_key_models(value)

    @field_validator("name", mode = "before")
    @classmethod
    def trim_name(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode = "after")
    def require_update(self):
        if not self.model_fields_set or any(
            getattr(self, field) is None for field in self.model_fields_set - {"allowed_models"}
        ):
            raise ValueError("Provide a name, access or allowed_models; only the last may be null")
        return self


class ApiKeyResponse(BaseModel):
    """Public representation of an API key (never contains the raw key)."""

    id: int
    name: str
    key_prefix: str = Field(..., description = "First 8 characters after sk-unsloth- for display")
    created_at: str
    last_used_at: Optional[str] = None
    expires_at: Optional[str] = None
    is_active: bool
    # Read-only: set by the server at mint.
    purpose: Optional[str] = None
    access: ApiKeyAccess = "full"
    allowed_models: Optional[list[str]] = None


class CreateApiKeyResponse(BaseModel):
    """Returned once when a key is created -- ``key`` is never shown again."""

    key: str = Field(..., description = "Full API key (shown once)")
    api_key: ApiKeyResponse


class ApiKeyListResponse(BaseModel):
    """List of API keys for the authenticated user."""

    api_keys: list[ApiKeyResponse]


class CreateAccountRequest(BaseModel):
    username: str

    @field_validator("username")
    @classmethod
    def validate_username(cls, value: str) -> str:
        return validate_account_username(value)


class AccountActiveRequest(BaseModel):
    is_active: bool


class AccountModelAccessRequest(BaseModel):
    model_allowlist: Optional[list[str]] = Field(
        None,
        description = "Hugging Face repo ids or org/* patterns; null or empty allows every model",
    )

    @field_validator("model_allowlist")
    @classmethod
    def validate_model_allowlist(cls, value: Optional[list[str]]) -> Optional[list[str]]:
        return normalize_model_allowlist(value)


class AccountPermissionsRequest(BaseModel):
    permissions: dict[str, StrictBool] = Field(
        ...,
        description = "Permission name -> granted (mcp, training, export); names left out are unchanged",
    )

    @field_validator("permissions")
    @classmethod
    def validate_permissions(cls, value: dict[str, bool]) -> dict[str, bool]:
        normalize_denied_permissions(value)
        return value


class AccountResponse(BaseModel):
    account_id: str
    username: str
    role: str
    is_active: bool
    created_at: str
    setup_code_pending: bool
    setup_status: Optional[Literal["pending", "expired", "password_not_set"]] = None
    model_allowlist: Optional[list[str]] = None
    login_alias: Optional[str] = None
    permissions: dict[str, bool] = Field(default_factory = dict)
    display_name: Optional[str] = None
    avatar_url: Optional[str] = None


class OwnerLoginAliasRequest(BaseModel):
    login_alias: Optional[str] = Field(
        None, description = 'Owner sign-in name; null, empty or "unsloth" clears it'
    )


class AccountListResponse(BaseModel):
    accounts: list[AccountResponse]


class AccountSetupResponse(BaseModel):
    account: AccountResponse
    setup_code: str
    setup_code_expires_at: str
