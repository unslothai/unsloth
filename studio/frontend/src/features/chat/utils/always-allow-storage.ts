// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isThreadIncognito } from "./incognito-threads";
import { isMcpToolName } from "./mcp-tool-name";

type Grants = Map<string, Map<string, string>>;
export const ALWAYS_ALLOW_PREFIX = "unsloth_chat_always_allow:";
const MAX_GRANTS = 500;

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
  for (let i = 0; i < localStorage.length; i++) {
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

export function loadAlwaysAllowed(current?: Grants, temporary?: ReadonlyMap<string, unknown>): Grants {
  const grants: Grants = new Map();
  try {
    for (const key of grantKeys()) {
      const pair = parseKey(key);
      if (!pair || !canSave(pair[0], pair[1], "", temporary) || !(Number(localStorage.getItem(key)) > 0)) continue;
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
export function rememberTool(scope: string, tool: string, connection: string, temporary: ReadonlyMap<string, unknown>): void {
  if (!canSave(scope, tool, connection, temporary)) return;
  try {
    localStorage.setItem(ALWAYS_ALLOW_PREFIX + JSON.stringify([scope, tool]), String(Date.now()));
    const keys = grantKeys();
    if (keys.length <= MAX_GRANTS) return;
    const ages = keys.map(key => ({ key, time: Number(localStorage.getItem(key)) || 0 }));
    ages.sort((a, b) => a.time - b.time);
    for (const { key } of ages.slice(0, -MAX_GRANTS)) localStorage.removeItem(key);
  } catch { /* memory only */ }
}

export function forgetAlwaysAllowed(current: Grants = new Map(), threads?: (string | null | undefined)[]): Grants {
  const forget = (scope: string) => !threads || threads.some(id => id && scope.endsWith(`:${id}`));
  try {
    for (const key of grantKeys()) {
      if (forget(parseKey(key)?.[0] ?? "")) localStorage.removeItem(key);
    }
  } catch { /* storage unavailable */ }
  return new Map([...current].filter(([scope]) => !forget(scope)));
}
