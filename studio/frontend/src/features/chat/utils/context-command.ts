// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Type-only imports: the node tests load this file directly.

import type { ChatCountTokensResponse } from "../api/chat-api";

const CONTEXT_COMMAND = "/context";

export function isContextCommand(text: string): boolean {
  return text.trim().toLowerCase() === CONTEXT_COMMAND;
}

type ContextSegmentKey = "system" | "tools" | "messages" | "memory" | "skills" | "mcp";

interface ContextSegment {
  key: ContextSegmentKey;
  tokens: number;
  names?: string[];
}

export interface ContextView {
  used: number;
  window: number;
  percent: number;
  segments: ContextSegment[];
  free: number;
  compactAt: { tokens: number; share: number } | null;
  toolNames: string[];
  mcpServers: string[];
  deferredMcp: string[];
  prompt: string | null;
}

export function deriveContextView(
  count: ChatCountTokensResponse,
  fallbackWindow: number | null,
): ContextView | null {
  const window = count.context_length || fallbackWindow;
  const parts = count.breakdown;
  if (!window || !parts) return null;
  const used = count.input_tokens;
  const budget = count.compaction_budget;
  const memory = parts.memory_tokens ?? 0;
  const skills = parts.skill_tokens ?? 0;
  const mcp = parts.mcp_tokens ?? 0;
  const mcpNames = new Set(parts.mcp_names ?? []);
  const otherNames = parts.tool_names.filter((name) => !mcpNames.has(name));
  const segments: ContextSegment[] = [{ key: "system", tokens: parts.system - memory }];
  if (parts.memory_tokens != null) segments.push({ key: "memory", tokens: memory });
  if (parts.skill_tokens != null) segments.push({ key: "skills", tokens: skills });
  if (otherNames.length || !mcpNames.size || parts.tools > skills + mcp) {
    segments.push({ key: "tools", tokens: parts.tools - skills - mcp, names: otherNames });
  }
  if (parts.mcp_tokens != null) {
    segments.push({ key: "mcp", tokens: mcp, names: [...mcpNames] });
  }
  segments.push({ key: "messages", tokens: parts.messages });
  return {
    used,
    window,
    percent: Math.min(100, Math.round((used / window) * 100)),
    segments,
    free: Math.max(0, window - used),
    compactAt: budget
      ? { tokens: budget, share: Math.min(1, budget / window) }
      : null,
    toolNames: parts.tool_names,
    mcpServers: parts.mcp_servers ?? [],
    deferredMcp: parts.deferred_mcp_names ?? [],
    prompt: count.prompt ?? null,
  };
}
