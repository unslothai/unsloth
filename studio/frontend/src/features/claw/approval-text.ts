// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ClawApproval } from "./types";

export type ApprovalActionId = "terminal" | "python" | "editFile" | "webSearch" | "mcp" | "browser" | "stopTraining" | "createSkill" | "other";
export type ApprovalOriginId = "chat" | "job" | "heartbeat" | "browser";

export function approvalAction(
  approval: Pick<ClawApproval, "kind" | "tool">,
): { id: ApprovalActionId; values?: Record<string, string> } {
  if (approval.kind === "browser") return { id: "browser" };
  const tool = approval.tool;
  if (tool === "terminal") return { id: "terminal" };
  if (tool === "python") return { id: "python" };
  if (tool === "edit_file") return { id: "editFile" };
  if (tool === "web_search") return { id: "webSearch" };
  // The studio tool asks for nothing else.
  if (tool === "studio") return { id: "stopTraining" };
  if (tool === "create_skill") return { id: "createSkill" };
  const mcp = /^mcp__(.+?)__(.+)$/.exec(tool);
  if (mcp) return { id: "mcp", values: { server: mcp[1], tool: mcp[2] } };
  return { id: "other", values: { tool } };
}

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
