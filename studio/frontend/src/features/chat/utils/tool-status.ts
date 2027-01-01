// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Mirrors NUDGE_TOOL_CALLS_STATUS in core/inference/tool_call_parser.py. */
export const NUDGE_TOOL_CALLS_STATUS = "Nudging tool calls";

export type ToolStatusKind =
  | "nudge"
  | "approval"
  | "terminal"
  | "web"
  | "computer"
  | "image"
  | "video"
  | "tool"
  | "queue";

const CALLED_TOOL = /^Calling: (?:.+ · )?([\w-]+)$/;

const PYTHON_STATUS_PREFIXES = ["Running Python:", "Running Python..."];
const COMMAND_STATUS_PREFIXES = ["Running:", "Running command..."];

const TERMINAL_STATUS_PREFIXES = [
  ...PYTHON_STATUS_PREFIXES,
  ...COMMAND_STATUS_PREFIXES,
  "Editing:",
  "Editing file...",
];

const WEB_STATUS_PREFIXES = [
  "Searching:",
  "Reading:",
  "Finding images:",
  "Reading page...",
  "Reading the page",
  "Opening a page...",
  "Reloading the page",
  "Running a script on the page",
  "Reading browsing history",
  "Searching browsing history:",
  "Switching tabs",
  "Listing browser tabs",
];

const COMPUTER_STATUS_PREFIXES = [
  "Using the computer",
  "Looking at the screen",
  "Looking closer at the screen",
  "Read the pointer position",
];

export function toolStatusKind(status: string): ToolStatusKind {
  if (status === NUDGE_TOOL_CALLS_STATUS) {
    return "nudge";
  }
  if (status.startsWith("Waiting for approval:")) return "approval";
  if (status.startsWith("Waiting for ")) {
    return "queue";
  }
  if (TERMINAL_STATUS_PREFIXES.some((prefix) => status.startsWith(prefix))) {
    return "terminal";
  }
  const tool = CALLED_TOOL.exec(status)?.[1];
  if (
    tool === "generate_image" ||
    tool === "edit_picture" ||
    tool === "view_image" ||
    status.startsWith("Generating image:") ||
    status.startsWith("Editing picture:") ||
    status.startsWith("Viewing image:")
  ) {
    return "image";
  }
  if (tool === "generate_video" || status.startsWith("Generating video:")) {
    return "video";
  }
  if (
    tool === "web_search" ||
    WEB_STATUS_PREFIXES.some((prefix) => status.startsWith(prefix))
  ) {
    return "web";
  }
  if (
    tool === "computer" ||
    COMPUTER_STATUS_PREFIXES.some((prefix) => status.startsWith(prefix))
  ) {
    return "computer";
  }
  return "tool";
}

export function toolStatusLabel(status: string): string {
  if (PYTHON_STATUS_PREFIXES.some((prefix) => status.startsWith(prefix))) {
    return "Running Python";
  }
  if (COMMAND_STATUS_PREFIXES.some((prefix) => status.startsWith(prefix))) {
    return "Running command";
  }
  const action = /^(Generating (?:image|video)|Editing picture|Typing):/.exec(status)?.[1];
  if (action) return action;

  // MCP status prefixes the server; hover shows it all.
  const call = CALLED_TOOL.exec(status);
  if (!call) return status.replace(/^Calling: /, "");

  const tool = call[1];
  if (tool === "generate_image") return "Generating image";
  if (tool === "edit_picture") return "Editing picture";
  if (tool === "generate_video") return "Generating video";

  const label = tool.replaceAll("_", " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}
