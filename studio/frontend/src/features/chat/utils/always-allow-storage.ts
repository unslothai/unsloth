// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isMcpToolName } from "./mcp-tool-name";

type Grants = Map<string, Map<string, string>>;
export const ALWAYS_ALLOW_KEY = "unsloth_chat_always_allow";
const MAX_SAVED_CHATS = 500;

function savedChat(scope: string): string {
  const colon = scope.indexOf(":");
  return colon > 0 ? scope.slice(colon + 1) : "";
}

export function loadAlwaysAllowed(current?: Grants, temporary?: ReadonlyMap<string, unknown>): Grants {
  const grants: Grants = new Map();
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(ALWAYS_ALLOW_KEY) ?? "[]");
    if (Array.isArray(raw)) {
      for (const entry of raw.slice(-MAX_SAVED_CHATS)) {
        if (!Array.isArray(entry)) continue;
        const [scope, tools] = entry;
        if (typeof scope !== "string" || !savedChat(scope) || !Array.isArray(tools)) continue;
        const allowed = new Map<string, string>();
        for (const tool of tools) {
          if (typeof tool === "string" && tool && !isMcpToolName(tool)) allowed.set(tool, "");
        }
        if (allowed.size) grants.set(scope, allowed);
      }
    }
  } catch {
    // Unreadable: every call asks again.
  }
  for (const [scope, tools] of current ?? []) {
    const thread = savedChat(scope);
    for (const [tool, connection] of tools) {
      if (thread && !temporary?.has(thread) && !connection && !isMcpToolName(tool)) continue;
      grants.set(scope, (grants.get(scope) ?? new Map()).set(tool, connection));
    }
  }
  return grants;
}

function save(grants: Grants): void {
  try {
    if (!grants.size) return localStorage.removeItem(ALWAYS_ALLOW_KEY);
    const entries = [...grants].slice(-MAX_SAVED_CHATS).map(([scope, tools]) => [scope, [...tools.keys()]]);
    localStorage.setItem(ALWAYS_ALLOW_KEY, JSON.stringify(entries));
  } catch {
    // Never leave a revoked choice on disk if rewriting fails.
    try { localStorage.removeItem(ALWAYS_ALLOW_KEY); } catch { /* storage unavailable */ }
  }
}

// Another window's storage event may still be queued. Apply only this edit.
export function rememberTool(scope: string, tool: string, connection: string, temporary: ReadonlyMap<string, unknown>): void {
  const thread = savedChat(scope);
  if (!thread || temporary.has(thread) || connection || isMcpToolName(tool)) return;
  const grants = loadAlwaysAllowed();
  const tools = grants.get(scope) ?? new Map();
  grants.delete(scope);
  grants.set(scope, tools.set(tool, ""));
  save(grants);
}

export function forgetAlwaysAllowed(current: Grants, threads?: (string | null | undefined)[]): Grants {
  const keep = ([scope]: [string, Map<string, string>]) =>
    !threads?.some((id) => id && scope.endsWith(`:${id}`));
  save(threads ? new Map([...loadAlwaysAllowed()].filter(keep)) : new Map());
  return threads ? new Map([...current].filter(keep)) : new Map();
}
