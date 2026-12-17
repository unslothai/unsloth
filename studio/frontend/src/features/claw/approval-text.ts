// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawApproval } from "./types";

export type ApprovalActionId = "terminal" | "python" | "editFile" | "webSearch" | "mcp" | "browser" | "other";
export type ApprovalOriginId = "chat" | "job" | "heartbeat" | "browser";

/** What an approval asks to do, as the id of its wording (claw.approvals.action.<id>) and the
 * values it takes, instead of the tool's internal name. */
export function approvalAction(
  approval: Pick<ClawApproval, "kind" | "tool">,
): { id: ApprovalActionId; values?: Record<string, string> } {
  if (approval.kind === "browser") return { id: "browser" };
  const tool = approval.tool;
  if (tool === "terminal") return { id: "terminal" };
  if (tool === "python") return { id: "python" };
  if (tool === "edit_file") return { id: "editFile" };
  if (tool === "web_search") return { id: "webSearch" };
  const mcp = /^mcp__(.+?)__(.+)$/.exec(tool);
  if (mcp) return { id: "mcp", values: { server: mcp[1], tool: mcp[2] } };
  return { id: "other", values: { tool } };
}

/** Where an approval came from: the id of its wording (claw.approvals.origin.<id>) and values. */
export function approvalOrigin(
  approval: Pick<ClawApproval, "kind" | "origin">,
): { id: ApprovalOriginId; values?: Record<string, string> } {
  if (approval.kind === "browser") return { id: "browser" };
  if (approval.origin.startsWith("job:")) {
    return { id: "job", values: { name: approval.origin.slice(4) } };
  }
  if (approval.origin === "heartbeat") return { id: "heartbeat" };
  return { id: "chat" };
}
