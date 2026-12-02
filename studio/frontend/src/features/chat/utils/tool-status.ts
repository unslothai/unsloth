// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors NUDGE_TOOL_CALLS_STATUS in backend core/inference/tool_call_parser.py; keep in sync. */
export const NUDGE_TOOL_CALLS_STATUS = "Nudging tool calls";

export type ToolStatusKind = "nudge" | "terminal" | "web" | "image" | "video" | "tool";

const CALLED_TOOL = /^Calling: (?:.+ · )?([\w-]+)$/;

export function toolStatusKind(status: string): ToolStatusKind {
  if (status === NUDGE_TOOL_CALLS_STATUS) {
    return "nudge";
  }
  if (status.startsWith("Running") || status.startsWith("Editing")) {
    return "terminal";
  }
  const tool = CALLED_TOOL.exec(status)?.[1];
  if (
    tool === "generate_image" ||
    tool === "view_image" ||
    status.startsWith("Generating image:") ||
    status.startsWith("Viewing image:")
  ) {
    return "image";
  }
  if (tool === "generate_video" || status.startsWith("Generating video:")) {
    return "video";
  }
  return status.startsWith("Calling: ") ? "tool" : "web";
}

export function toolStatusLabel(status: string): string {
  // MCP status includes the server before the tool name. The full status is available on hover.
  const call = CALLED_TOOL.exec(status);
  if (!call) return status.replace(/^Calling: /, "");

  const tool = call[1];
  if (tool === "generate_image") return "Generating image";
  if (tool === "generate_video") return "Generating video";

  const label = tool.replaceAll("_", " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}
