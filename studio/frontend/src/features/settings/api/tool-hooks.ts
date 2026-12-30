// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/settings/tool-hooks";

export type ToolHookAction = "ask" | "deny";

export type ToolHookRule = {
  id?: string;
  name: string;
  enabled: boolean;
  tool: string;
  field: string;
  pattern: string;
  action: ToolHookAction;
  /** Empty applies the rule to every chat. */
  project_id: string;
};

export function newToolHookRule(): ToolHookRule {
  return {
    name: "",
    enabled: true,
    tool: "terminal",
    field: "",
    pattern: "",
    action: "ask",
    project_id: "",
  };
}

/** A row the user left blank is dropped on save rather than stored as an every-tool rule. */
export function isBlankToolHookRule(rule: ToolHookRule): boolean {
  return !rule.name.trim() && !rule.pattern.trim() && !rule.field.trim() && !rule.tool.trim();
}

export function sameToolHookRules(a: ToolHookRule[], b: ToolHookRule[]): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export type LoadedToolHooks = {
  rules: ToolHookRule[];
  /** The stored rules could not be read, so every tool call is refused until a save replaces them. */
  damaged: boolean;
};

export async function loadToolHooks(fallbackMessage: string): Promise<LoadedToolHooks> {
  const res = await authFetch(ROUTE);
  // An older backend: hide the section instead of showing an unactionable error.
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  const body = (await res.json()) as { rules: ToolHookRule[]; damaged?: boolean };
  return { rules: body.rules, damaged: body.damaged === true };
}

export async function updateToolHooks(
  rules: ToolHookRule[],
  fallbackMessage: string,
): Promise<ToolHookRule[]> {
  const res = await authFetch(ROUTE, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rules: rules.filter((rule) => !isBlankToolHookRule(rule)) }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { rules: ToolHookRule[] }).rules;
}
