# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import threading
import time

from state import network_requests
from core.inference.web_access_policy import site_decision
from utils import network_firewall

ASK_TIMEOUT_SECONDS = 300.0


class NetworkGate:
    """Built on the tool's own thread, asked from the proxy's: the account is read once, here."""

    def __init__(
        self,
        tool: str,
        session_id,
        thread_id,
        output_callback,
        cancel_event,
        task = None,
        agreed_site = None,
    ) -> None:
        from utils.account_context import current_account_id, is_owner_context, via_api_key_context

        self.tool = tool
        self.session_id = session_id or ""
        from core.inference.file_history import current_turn

        self.thread_id = thread_id or ""
        turn = current_turn()
        self.user_message_id = turn[1] if turn and turn[0] == self.thread_id else ""
        self.chat = self.thread_id or session_id or ""
        self.account_id = current_account_id()
        from core.inference.llama_keepwarm import _unattended

        attended = not via_api_key_context() and not _unattended.get()
        self.can_always = attended and is_owner_context()
        # Task.tee stores process text, not card events. The chat detaches at handoff.
        if task is not None:
            output_callback = task.forward
        self._output = output_callback if attended else None
        self._detached = task.handed_off if task is not None else None
        self._cancel = cancel_event
        self._agreed = agreed_site
        self._closed = threading.Event()
        self._one_question = threading.Lock()
        self.refusals: list[str] = []
        self._selected: set[str] = set()
        self.waited = 0.0

    def _stopped(self) -> bool:
        return (
            self._closed.is_set()
            or (self._cancel is not None and self._cancel.is_set())
            or (self._detached is not None and self._detached.is_set())
        )

    def _question(self, kind: str, host: str, port: int, **extra) -> str:
        request_id, slot = network_requests.begin_request(
            self.session_id,
            self.account_id,
            host,
            kind,
            thread_id = self.thread_id,
            user_message_id = self.user_message_id,
        )
        question = {
            "id": request_id,
            "session_id": self.session_id,
            "kind": kind,
            "host": host,
            "port": port,
            "tool": self.tool,
            "can_always": kind == "website" and self.can_always,
            **extra,
        }
        try:
            self._output({"network_request": question})
        except Exception:
            network_requests.discard_request(request_id)
            raise
        asked_at = time.monotonic()
        try:
            decision = network_requests.wait_request(
                request_id,
                slot,
                self._stopped,
                ASK_TIMEOUT_SECONDS,
                remind = lambda: self._output({"network_request": question}),
            )
        finally:
            self.waited += time.monotonic() - asked_at
            self._output({"network_request": {"id": request_id, "done": True}})
        if kind == "website" and decision != "deny" and slot["clicked"]:
            network_requests.grant(self.account_id, self.chat, host, "clicked")
        return decision

    def _refuse(self, host: str, port: int, refusal: str) -> None:
        network_requests.record(self.tool, host, port, "refused")
        if refusal not in self.refusals:
            self.refusals.append(refusal)

    def _ask(self, host: str, port: int) -> str | None:
        if self._output is None:
            return f"{host} is not an allowed website and nobody is in the chat to approve it"
        with self._one_question:
            verdict = site_decision(host)
            if verdict != "ask":
                return None if verdict == "allow" else _refusal(host)
            if network_requests.granted(self.account_id, self.chat, host):
                return None
            declined = f"the connection to {host} was not approved in the chat"
            if self._stopped() or declined in self.refusals:
                return declined
            decision = self._question("website", host, port)
            if decision == "deny":
                return declined
            if site_decision(host) == "deny":
                return _refusal(host)
            if decision == "selected":
                self._selected.add(host)
            else:
                network_requests.grant(self.account_id, self.chat, host)
            return None

    def check(
        self,
        host: str,
        port: int,
        *,
        prompt: bool = True,
    ) -> str | None:
        host = host.lower().rstrip(".")
        verdict = site_decision(host)
        if verdict == "allow":
            return None
        if verdict == "deny":
            refusal = _refusal(host)
        elif (
            self._agreed(host)
            if self._agreed
            else network_requests.granted(self.account_id, self.chat, host)
        ):
            return None
        elif not prompt and host in self._selected and not self._stopped():
            return None
        elif self._agreed or not prompt:
            refusal = _refusal(host)
        else:
            refusal = self._ask(host, port)
        if refusal:
            self._refuse(host, port, refusal)
        return refusal

    def sending(self, host: str, port: int, sent: int) -> bool:
        host = host.lower().rstrip(".")
        megabytes = network_firewall.UPLOAD_BUDGET_BYTES // 1_000_000
        refusal = f"sending more than {megabytes} MB to {host} was not approved in the chat"
        if refusal in self.refusals:
            return False
        total = network_requests.add_sent(self.account_id, self.chat, host, sent)
        if total <= network_firewall.UPLOAD_BUDGET_BYTES or network_requests.granted(
            self.account_id, self.chat, host, "uploads"
        ):
            return True
        with self._one_question:
            allowed = network_requests.granted(self.account_id, self.chat, host, "uploads") or (
                self._output is not None
                and not self._stopped()
                and refusal not in self.refusals
                and self._question("upload", host, port, sent = total) != "deny"
            )
            if not allowed:
                network_requests.add_sent(self.account_id, self.chat, host, -sent)
                self._refuse(host, port, refusal)
                return False
        network_requests.grant(self.account_id, self.chat, host, "uploads")
        return True

    def note(self) -> str:
        if not self.refusals:
            return ""
        return "\n[Unsloth network] Refused: " + "; ".join(self.refusals[:10]) + "\n"

    def record(self, host: str, port: int, sent: int, received: int) -> None:
        network_requests.record(
            self.tool, host.lower().rstrip("."), port, "allowed", sent, received
        )

    def close(self) -> None:
        self._closed.set()


def _refusal(host: str) -> str:
    if network_firewall.blocks(host):
        return f"{host} is a blocked website (Settings > Security)"
    return f"{host} is not an allowed website (Settings > Security > Allowed websites)"
