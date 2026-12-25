# SPDX-License-Identifier: AGPL-3.0-only
"""Structured, local-first memory for Unsloth Studio.

The package extends ``core.chat_memory`` rather than replacing it: legacy
key/value entries stay readable, and every legacy write is mirrored into the
structured records so existing chats, tools and settings keep working.
"""

from core.memory import store

__all__ = ["store"]
