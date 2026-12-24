// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Scope ("session:thread") -> tool name -> app connection ("" for built-in tools). */
export type AlwaysAllowed = Map<string, Map<string, string>>;

/** Wiped with the other unsloth keys when the account changes. */
export const ALWAYS_ALLOW_KEY = "unsloth_chat_always_allow";
const MAX_SAVED_CHATS = 500;

/** Built-in tools only: an app's choice lives on its server, and a copy here could outlive a stricter one. */
function isSavedTool(tool: string, connection: string): boolean {
  return connection === "" && !tool.startsWith("mcp__");
}

/** The chat a scope names, or "" for a run with no saved chat yet, whose scope other chats would share. */
function scopeThread(scope: string): string {
  return scope.slice(scope.indexOf(":") + 1 || scope.length);
}

function splitSaved(grants: AlwaysAllowed, isTemporary: (threadId: string) => boolean) {
  const saved: [string, string[]][] = [];
  const unsaved: AlwaysAllowed = new Map();
  for (const [scope, tools] of grants) {
    const thread = scopeThread(scope);
    const keep = thread !== "" && !isTemporary(thread);
    const names = [...tools].filter(([tool, connection]) => keep && isSavedTool(tool, connection));
    if (names.length > 0) saved.push([scope, names.map(([tool]) => tool)]);
    if (names.length < tools.size) {
      const rest = [...tools].filter(([tool, connection]) => !keep || !isSavedTool(tool, connection));
      unsaved.set(scope, new Map(rest));
    }
  }
  return { saved, unsaved };
}

export function loadAlwaysAllowed(): AlwaysAllowed {
  const grants: AlwaysAllowed = new Map();
  try {
    const raw: unknown = JSON.parse(localStorage.getItem(ALWAYS_ALLOW_KEY) ?? "[]");
    if (!Array.isArray(raw)) return grants;
    for (const entry of raw) {
      if (!Array.isArray(entry)) continue;
      const [scope, tools] = entry as unknown[];
      if (typeof scope !== "string" || !scopeThread(scope) || !Array.isArray(tools)) continue;
      const names = tools.filter((tool): tool is string => typeof tool === "string" && isSavedTool(tool, ""));
      if (names.length > 0) grants.set(scope, new Map(names.map((tool) => [tool, ""])));
    }
  } catch {
    // Unreadable: every call asks again.
  }
  return grants;
}

export function saveAlwaysAllowed(grants: AlwaysAllowed, isTemporary: (threadId: string) => boolean): void {
  const { saved } = splitSaved(grants, isTemporary);
  try {
    if (saved.length > 0) localStorage.setItem(ALWAYS_ALLOW_KEY, JSON.stringify(saved.slice(-MAX_SAVED_CHATS)));
    else localStorage.removeItem(ALWAYS_ALLOW_KEY);
  } catch {
    // Storage unavailable: grants last until Studio closes.
  }
}

/** Another window's saved grants, with this window's unsaved ones. */
export function withSavedAlwaysAllowed(
  grants: AlwaysAllowed,
  isTemporary: (threadId: string) => boolean,
): AlwaysAllowed {
  const next = loadAlwaysAllowed();
  for (const [scope, tools] of splitSaved(grants, isTemporary).unsaved) {
    next.set(scope, new Map([...(next.get(scope) ?? []), ...tools]));
  }
  return next;
}
