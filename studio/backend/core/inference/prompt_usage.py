# SPDX-License-Identifier: AGPL-3.0-only

import copy


class PromptUsage:
    def __init__(self, window):
        self.window = window
        self.prefix = None
        self.scope = None

    def prepare(self, client, model, tools, choice):
        if tools and len(tools) > 256:
            self.prefix = self.scope = None
            return
        identity = getattr(client, "prompt_template_identity", None)
        peer = (client, getattr(client, "base_url", None))
        scope = (peer, model, identity(model) if identity else None, tools, choice)
        if self.scope != scope:
            self.prefix = None
            self.scope = (*scope[:3], copy.deepcopy(tools), copy.deepcopy(choice))

    def record(self, messages, usage):
        self.prefix = None
        count = (usage or {}).get("prompt_tokens")
        # Billed iterations do not describe the prefix that will be sent again.
        if usage and (
            usage.get("compaction_input_tokens")
            or usage.get("compaction_output_tokens")
            or ("context_tokens" in usage and usage["context_tokens"] != usage.get("total_tokens"))
        ):
            return
        if (
            type(count) is int
            and 0 < count <= self.window
            and self.scope is not None
            and messages
            and len(messages) <= 2048
            and all(isinstance(m.get("content") or "", str) for m in messages)
        ):
            # The loop can shorten results in place between requests.
            self.prefix = [
                dict(m)
                if all(type(v) in (str, int, bool, type(None)) for v in m.values())
                else copy.deepcopy(m)
                for m in messages
            ]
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
