// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/settings/tool-hooks";

export type ToolHookAction = "allow" | "ask" | "deny";
export type ToolHookScope = "global" | "model" | "project";

export type ToolHookRule = {
  id?: string;
  name: string;
  enabled: boolean;
  event: "pre_tool_use";
  tool: string;
  field: string;
  pattern: string;
  action: ToolHookAction;
  scope: ToolHookScope;
  scope_value: string;
};

export function newToolHookRule(): ToolHookRule {
  return {
    name: "",
    enabled: true,
    event: "pre_tool_use",
    tool: "terminal",
    field: "",
    pattern: "",
    action: "ask",
    scope: "global",
    scope_value: "",
  };
}

/** A row the user left blank is dropped on save rather than stored as an every-tool rule. */
export function isBlankToolHookRule(rule: ToolHookRule): boolean {
  return !rule.name.trim() && !rule.pattern.trim() && !rule.field.trim() && !rule.tool.trim();
}

export function sameToolHookRules(a: ToolHookRule[], b: ToolHookRule[]): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

export async function loadToolHooks(fallbackMessage: string): Promise<ToolHookRule[]> {
  const res = await authFetch(ROUTE);
  // An older backend: hide the section instead of showing an unactionable error.
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return ((await res.json()) as { rules: ToolHookRule[] }).rules;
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
