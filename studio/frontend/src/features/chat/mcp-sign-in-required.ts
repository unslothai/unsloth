// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { splitMcpToolName } from "./utils/mcp-tool-name.ts";

// Mirrors call_tool_sync's sign-in branch in studio/backend/core/inference/mcp_client.py.
const SIGN_IN_ERROR = /^Error: MCP tool '.*?' did not run: (.*)/;
const ADVICE_SUFFIX = " Tell the user.";

function resultText(result: unknown): string | null {
  if (typeof result === "string") return result;
  if (typeof result !== "object" || result === null) return null;
  const text = (result as { text?: unknown }).text;
  return typeof text === "string" ? text : null;
}

/** The connector a failed MCP call needs a sign-in for, with the backend's sentence saying why. */
export function mcpSignInRequired(
  toolName: unknown,
  result: unknown,
): { serverId: string; message: string } | null {
  const parts = typeof toolName === "string" ? splitMcpToolName(toolName) : null;
  const text = resultText(result);
  if (!parts || text === null) return null;
  const reason = SIGN_IN_ERROR.exec(text)?.[1];
  if (!reason?.includes("Sign in")) return null;
  return {
    serverId: parts.serverId,
    message: reason.endsWith(ADVICE_SUFFIX)
      ? reason.slice(0, -ADVICE_SUFFIX.length)
      : reason,
  };
}
