# SPDX-License-Identifier: AGPL-3.0-only
"""A provider's last prompt measurement, scoped to one transport and user request."""

import copy


class PromptUsage:
    def __init__(self, window):
        self.window = window
        self.prefix = None
        self.scope = None

    def prepare(self, client, model, tools, choice):
        identity = getattr(client, "prompt_template_identity", None)
        peer = (client, getattr(client, "base_url", None))
        scope = (peer, model, identity(model) if identity else None, tools, choice)
        if self.scope != scope:
            self.prefix = None
            self.scope = (*scope[:3], copy.deepcopy(tools), copy.deepcopy(choice))

    def record(self, messages, usage):
        self.prefix = None
        count = (usage or {}).get("prompt_tokens")
        if (
            type(count) is int
            and 0 < count <= self.window
            and messages
            and all(isinstance(m.get("content") or "", str) for m in messages)
        ):
            # The loop can shorten results in place between requests.
            self.prefix = copy.deepcopy(messages)
            self.tokens = count

    def estimate(self, messages, tools, fallback):
        if self.prefix and tools == self.scope[3] and messages[: len(self.prefix)] == self.prefix:
            suffix = messages[len(self.prefix) :]
            if not suffix:
                return self.tokens
            if all(isinstance(m.get("content") or "", str) for m in suffix):
                from core.inference.context_window import estimate_messages_tokens_conservative
                extra = estimate_messages_tokens_conservative(suffix)
                return self.tokens + extra + max(8, (extra + 7) // 8)
        return fallback(messages)
