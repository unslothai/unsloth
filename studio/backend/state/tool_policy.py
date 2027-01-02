# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""CLI --enable-tools/--disable-tools beats the request, except True on /v1/messages, where request decides."""

import contextvars
from contextlib import contextmanager
from functools import partial, wraps
from typing import Any, Callable, Iterator, Optional

_tool_policy: Optional[bool] = None
_tool_policy_default: Optional[bool] = None

# Per-request hard-off so public surfaces refuse tools even under a CLI `--enable-tools`.
_force_disabled: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tool_policy_force_disabled", default = False
)
_direct_local: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tool_policy_direct_local", default = False
)
# In-process approval rule: (name, args) -> True asks, False never, None defers; inherited by tasks and tool threads.
confirmation_override: contextvars.ContextVar[Optional[Callable[[str, Any], Optional[bool]]]] = (
    contextvars.ContextVar("tool_policy_confirmation_override", default = None)
)


def confirm_gate_armed(confirm_tool_calls: bool, bypass_permissions: bool) -> bool:
    """Full access drops the sandbox, but a caller's own rule still decides what asks."""
    return bool(confirm_tool_calls) and (
        not bypass_permissions or confirmation_override.get() is not None
    )


# Set with _force_disabled for a key that may still search the web.
_web_search_kept: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "tool_policy_web_search_kept", default = False
)


def require_tool_access(
    permission_mode: Optional[str] = None,
    *,
    bypass_permissions: bool = False,
    disable_sandbox: bool = False,
    sandbox_level: Optional[str] = None,
) -> None:
    if permission_mode != "full" and not bypass_permissions and not disable_sandbox:
        if sandbox_level == "low":
            from auth.policy import api_full_access_refused
            if api_full_access_refused():
                from fastapi import HTTPException
                raise HTTPException(
                    status_code = 400,
                    detail = "Sandbox Low (sandbox_level 'low') is off for API keys: Python and Terminal "
                    "run in the OS sandbox. Use sandbox_level 'high', or set "
                    "UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1 on the server to allow it.",
                )
        return
    from auth.policy import api_full_access_refused, full_access_permitted
    from fastapi import HTTPException

    if not full_access_permitted():
        raise HTTPException(
            status_code = 400,
            detail = "Full access is only available to the installation owner.",
        )
    if api_full_access_refused():
        raise HTTPException(
            status_code = 400,
            detail = "Full access (bypass_permissions, permission_mode 'full', disable_sandbox) is off for "
            "API keys: tools run in the sandbox. Use permission_mode 'auto', 'ask' or 'off', or set "
            "UNSLOTH_STUDIO_ALLOW_API_FULL_ACCESS=1 on the server to allow it.",
        )


def normalize_tool_permissions(
    permission_mode: Optional[str], bypass_permissions: bool
) -> tuple[str, bool]:
    require_tool_access(permission_mode, bypass_permissions = bypass_permissions)
    if permission_mode == "full" or bypass_permissions:
        return "full", True
    if permission_mode is None:
        return "auto", False
    if permission_mode not in ("ask", "auto", "off"):
        return "ask", False
    return permission_mode, False


OS_SANDBOXED_TOOLS = frozenset({"python", "terminal"})


def _is_computer_tool(name: str) -> bool:
    from core.inference.computer_use import is_computer_tool
    return is_computer_tool(name)


SANDBOX_LEVELS = ("high", "low")


def normalize_sandbox_level(value: Optional[str]) -> str:
    """An unknown value raises, so it never silently loosens to "low"."""
    if value is None:
        return "high"
    level = str(value).strip().lower()
    if level not in SANDBOX_LEVELS:
        raise ValueError(f"sandbox_level must be 'high' or 'low', not {value!r}")
    return level


def runs_without_os_sandbox(name: str, sandbox_level: Optional[str]) -> bool:
    return name in OS_SANDBOXED_TOOLS and sandbox_level == "low"


def off_mode_still_gates(
    name: str,
    sandbox_level: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    """Whether "off" must still ask for this tool. Cached check only; unknown counts as not isolated."""
    # The desktop is outside every sandbox, so "off" keeps asking about what is risky there.
    if _is_computer_tool(name):
        return True
    if name not in OS_SANDBOXED_TOOLS:
        return False
    if runs_without_os_sandbox(name, sandbox_level):
        return True
    from core.inference.os_sandbox import cached_tool_isolation
    from core.inference.tools import workdir_scan_overran

    return cached_tool_isolation(name) is not True or workdir_scan_overran(session_id)


def tool_call_may_prompt(
    *,
    confirm_tool_calls: bool,
    bypass_permissions: bool,
    permission_mode: Optional[str],
    name: str,
    sandbox_level: Optional[str] = None,
    session_id: Optional[str] = None,
) -> bool:
    if not confirm_tool_calls or bypass_permissions:
        return False
    if permission_mode == "off":
        return off_mode_still_gates(name, sandbox_level, session_id)
    if permission_mode == "auto":
        from core.inference.tools import is_always_safe_tool
        return not is_always_safe_tool(name)
    return True


def can_ask_the_user(
    *, confirm_tool_calls: bool, bypass_permissions: bool, permission_mode: Optional[str]
) -> bool:
    from core.inference.llama_keepwarm import is_unattended

    rule = confirmation_override.get()
    if rule is not None:
        return bool(confirm_tool_calls) and getattr(rule, "can_ask", lambda: False)()
    return (
        bool(confirm_tool_calls)
        and not bypass_permissions
        and permission_mode != "off"
        and not is_unattended()
    )


def needs_tool_confirmation(
    *,
    confirm_tool_calls: bool,
    bypass_permissions: bool,
    permission_mode: Optional[str],
    name: str,
    arguments,
    is_high_risk = None,
    never_needs = None,
    sandbox_level: Optional[str] = None,
    session_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    python_analyses = None,
) -> bool:
    if is_high_risk is None or never_needs is None:
        from core.inference import tools
        is_high_risk = is_high_risk or tools.is_high_risk_tool_call
        never_needs = never_needs or tools.never_needs_approval
    rule = confirmation_override.get()
    verdict = rule(name, arguments) if rule is not None and confirm_tool_calls else None
    if verdict is not None:
        return bool(verdict)
    if not confirm_tool_calls or bypass_permissions or never_needs(name):
        return False
    if permission_mode in ("off", "auto") and _is_computer_tool(name):
        from core.inference.computer_use import policy as computer_policy

        # Per conversation: a project's chats share session_id, and each asks for itself.
        return computer_policy.needs_confirmation(arguments, thread_id or session_id)
    if name.startswith("mcp__"):
        from core.inference.mcp_permissions import needs_approval
        return needs_approval(
            name,
            arguments,
            permission_mode,
            lambda: _classify(is_high_risk, name, arguments, sandbox_level, python_analyses),
        )
    if permission_mode == "off":
        return off_mode_still_gates(name, sandbox_level, session_id) and _classify(
            is_high_risk, name, arguments, sandbox_level, python_analyses, session_id
        )
    if permission_mode == "auto":
        return _classify(is_high_risk, name, arguments, sandbox_level, python_analyses, session_id)
    return True


def _classify(
    is_high_risk,
    name: str,
    arguments,
    sandbox_level: Optional[str],
    python_analyses = None,
    session_id: Optional[str] = None,
) -> bool:
    """The risk check, told the level: under Low the Terminal's shell is the host's."""
    from core.inference.tools import classifying_under, using_python_call_analyses
    with classifying_under(sandbox_level, session_id), using_python_call_analyses(python_analyses):
        try:
            return bool(is_high_risk(name, arguments))
        except RecursionError:
            return True


def requires_os_isolation(
    *,
    confirm_tool_calls: bool,
    bypass_permissions: bool,
    permission_mode: Optional[str],
    name: str,
    arguments,
    prompted: bool,
    is_high_risk = None,
    sandbox_level: Optional[str] = None,
    session_id: Optional[str] = None,
    python_analyses = None,
) -> bool:
    """True means tool_execution_mode must be required; prompted is passed in to avoid a cache race."""
    if prompted or not confirm_tool_calls or bypass_permissions or permission_mode != "off":
        return False
    if name not in OS_SANDBOXED_TOOLS or runs_without_os_sandbox(name, sandbox_level):
        return False
    if is_high_risk is None:
        from core.inference.tools import is_high_risk_tool_call as is_high_risk
    # Without isolation the call was gated by the session-aware answer; "required" would refuse it.
    gated = off_mode_still_gates(name, sandbox_level, session_id)
    return _classify(
        is_high_risk, name, arguments, sandbox_level, python_analyses, session_id if gated else None
    )


def account_tool_stream(stream):
    from utils.account_context import (
        current_account,
        is_owner_context,
        run_as,
        via_api_key_context,
    )

    # Owner API-key requests are rebound too: the tool thread must know it came from an API key.
    if is_owner_context() and not via_api_key_context():
        return stream
    account = current_account()

    @wraps(stream)
    def scoped(invoke, *args, **kwargs):
        return stream(partial(run_as, account, invoke), *args, **kwargs)

    return scoped


def _tunnel_blocks_tools() -> bool:
    from utils.host_policy import tunnel_connector_active

    if _direct_local.get() or not tunnel_connector_active():
        return False
    from utils.remote_access_settings import remote_access_allows_tools

    return not remote_access_allows_tools()


def get_cli_tool_policy() -> Optional[bool]:
    """Ignores the tunnel's tool-call block."""
    if _force_disabled.get():
        return False
    return _tool_policy


def get_tool_policy() -> Optional[bool]:
    if _force_disabled.get() or _tunnel_blocks_tools():
        return False
    return _tool_policy


def tool_calls_paused() -> bool:
    return get_cli_tool_policy() is not False and _tunnel_blocks_tools()


TOOL_CALLS_PAUSED_MESSAGE = (
    "Tool calls are paused while Cloudflare HTTPS is on. "
    "Turn on Allow tool calls in the Cloudflare HTTPS settings to run them."
)


def tools_off_message() -> str:
    return TOOL_CALLS_PAUSED_MESSAGE if tool_calls_paused() else "Tools are disabled on this server"


def get_tool_policy_default() -> Optional[bool]:
    """Default for omitted `enable_tools`: None unless `unsloth studio run` installed one."""
    if _force_disabled.get():
        return False
    return _tool_policy_default


def conversation_recall_allowed() -> bool:
    """`--disable-tools` keeps conversation recall; `tools_force_disabled` does not."""
    return not (_force_disabled.get() or _web_search_kept.get())


def force_disable_tools_for_request(*, keep_web_search: bool = False) -> None:
    _force_disabled.set(True)
    _web_search_kept.set(keep_web_search)


def allow_web_search_for_request() -> None:
    """--disable-tools and the tunnel's pause still apply."""
    if _web_search_kept.get():
        _force_disabled.set(False)


@contextmanager
def tools_force_disabled() -> Iterator[None]:
    token = _force_disabled.set(True)
    try:
        yield
    finally:
        _force_disabled.reset(token)


class DirectLocalToolsMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        from starlette.requests import HTTPConnection
        from utils.client_ip import is_direct_local_request

        token = _direct_local.set(is_direct_local_request(HTTPConnection(scope)))
        try:
            await self.app(scope, receive, send)
        finally:
            _direct_local.reset(token)


def set_tool_policy(value: Optional[bool]) -> None:
    if value is not None and not isinstance(value, bool):
        raise TypeError(f"tool_policy must be Optional[bool], got {type(value).__name__}")
    global _tool_policy
    _tool_policy = value


def set_tool_policy_default(value: Optional[bool]) -> None:
    if value is not None and not isinstance(value, bool):
        raise TypeError(f"tool_policy_default must be Optional[bool], got {type(value).__name__}")
    global _tool_policy_default
    _tool_policy_default = value


def reset_tool_policy() -> None:
    global _tool_policy, _tool_policy_default
    _tool_policy = None
    _tool_policy_default = None
