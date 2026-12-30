// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isThreadIncognito } from "./incognito-threads";
import { isMcpToolName } from "./mcp-tool-name";

type Grants = Map<string, Map<string, string>>;
export const ALWAYS_ALLOW_PREFIX = "unsloth_chat_always_allow:";
const REVISION_KEY = "unsloth_chat_tool_choice_revision";
const MAX_GRANTS = 500;

export function toolChoiceRevision(): string | null | undefined {
  try {
    return localStorage.getItem(REVISION_KEY);
  } catch {
    return undefined;
  }
}

function threadOf(scope: string): string {
  const colon = scope.indexOf(":");
  return colon > 0 ? scope.slice(colon + 1) : "";
}

function canSave(scope: string, tool: string, connection: string, temporary?: ReadonlyMap<string, unknown>) {
  const id = threadOf(scope);
  return id && !temporary?.has(id) && !isThreadIncognito(id) && !connection && tool && !isMcpToolName(tool);
}

function grantKeys(): string[] {
  const keys: string[] = [];
  for (let i = 0, n = localStorage.length; i < n; i++) {
    const key = localStorage.key(i);
    if (key?.startsWith(ALWAYS_ALLOW_PREFIX)) keys.push(key);
  }
  return keys;
}

function parseKey(key: string): [string, string] | undefined {
  try {
    const pair: unknown = JSON.parse(key.slice(ALWAYS_ALLOW_PREFIX.length));
    if (Array.isArray(pair) && pair.length === 2 && typeof pair[0] === "string" && typeof pair[1] === "string") {
      return [pair[0], pair[1]];
    }
  } catch { /* malformed key */ }
}

function savedAt(key: string): number {
  const raw = localStorage.getItem(key);
  const time = Number(raw);
  return Number.isSafeInteger(time) && time > 0 && String(time) === raw ? time : 0;
}

function recentFirst(keys: string[]) {
  return keys.map(key => ({ key, time: savedAt(key) })).sort((a, b) => b.time - a.time);
}

export function loadAlwaysAllowed(
  current?: Grants,
  temporary?: ReadonlyMap<string, unknown>,
  changedKey?: string | null,
): Grants {
  const grants: Grants = new Map();
  try {
    // One reset sends one event per key. The first refresh can cover the whole batch.
    if (current && changedKey) {
      const pair = parseKey(changedKey);
      if (!pair) return current;
      const allowed = current.get(pair[0])?.get(pair[1]) === "";
      if (allowed === Boolean(savedAt(changedKey))) return current;
    }
    const keys = grantKeys();
    const recent = keys.length > MAX_GRANTS ? recentFirst(keys).slice(0, MAX_GRANTS).map(item => item.key) : keys;
    for (const key of recent) {
      const pair = parseKey(key);
      if (!pair || !canSave(pair[0], pair[1], "", temporary) || !savedAt(key)) continue;
      const [scope, tool] = pair;
      grants.set(scope, (grants.get(scope) ?? new Map()).set(tool, ""));
    }
  } catch {
    grants.clear();
  }
  for (const [scope, tools] of current ?? []) {
    for (const [tool, connection] of tools) {
      if (!canSave(scope, tool, connection, temporary)) {
        grants.set(scope, (grants.get(scope) ?? new Map()).set(tool, connection));
      }
    }
  }
  return grants;
}

// Independent keys: a concurrent grant must never rewrite another window's revocation.
export function rememberTool(
  scope: string, tool: string, connection: string,
  temporary: ReadonlyMap<string, unknown>, next: Grants,
): void {
  if (!canSave(scope, tool, connection, temporary)) return;
  try {
    localStorage.setItem(ALWAYS_ALLOW_PREFIX + JSON.stringify([scope, tool]), String(Date.now()));
    if (localStorage.length <= MAX_GRANTS) return;
    const keys = grantKeys();
    if (keys.length <= MAX_GRANTS) return;
    for (const { key } of recentFirst(keys).slice(MAX_GRANTS)) {
      localStorage.removeItem(key);
      const pair = parseKey(key);
      if (!pair || next.get(pair[0])?.get(pair[1]) !== "" || !canSave(pair[0], pair[1], "", temporary)) continue;
      const [session, name] = pair;
      const tools = new Map(next.get(session));
      tools.delete(name);
      if (tools.size) next.set(session, tools);
      else next.delete(session);
    }
  } catch { /* memory only */ }
}

export function forgetAlwaysAllowed(current: Grants = new Map(), threads?: (string | null | undefined)[]): Grants {
  const forget = (scope: string) => !threads || threads.some(id => id && scope.endsWith(`:${id}`));
  try {
    for (const key of grantKeys()) {
      if (forget(parseKey(key)?.[0] ?? "")) localStorage.removeItem(key);
    }
    // The first approval can still be in flight, with no key to remove.
    localStorage.setItem(REVISION_KEY, `${Date.now()}.${Math.random()}`);
  } catch { /* storage unavailable */ }
  return new Map([...current].filter(([scope]) => !forget(scope)));
}
