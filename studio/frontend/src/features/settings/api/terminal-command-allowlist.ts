// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";

import { SettingsRouteAbsentError } from "./settings-route-absent";

const ROUTE = "/api/command-allowlist";

function parseCommands(body: unknown): string[] {
  const commands = (body as { commands?: unknown } | undefined)?.commands;
  return Array.isArray(commands)
    ? commands.filter((entry): entry is string => typeof entry === "string")
    : [];
}

/** The terminal commands that run without an approval prompt, exactly as the server stores them. */
export async function loadCommandAllowlist(fallbackMessage: string): Promise<string[]> {
  const res = await authFetch(ROUTE);
  // An older backend: hide the section instead of showing an unactionable error.
  if (res.status === 404) throw new SettingsRouteAbsentError(ROUTE);
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}

export async function addAllowedCommand(
  command: string,
  fallbackMessage: string,
): Promise<string[]> {
  const res = await authFetch(ROUTE, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ command }),
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}

export async function removeAllowedCommand(
  command: string,
  fallbackMessage: string,
): Promise<string[]> {
  const res = await authFetch(`${ROUTE}?command=${encodeURIComponent(command)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await readFastApiError(res, fallbackMessage));
  return parseCommands(await res.json());
}

