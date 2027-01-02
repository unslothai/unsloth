// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  IMAGE_SENTINEL_TOOLS,
  isSandboxToolResult,
} from "../../../components/assistant-ui/sandbox-files.ts";

// Replay data that cloud providers keep in the arguments; `google` can hold a whole picture as base64.
const REPLAY_ARGUMENTS = new Set([
  "_server_tool",
  "openai_image_generation_call_id",
  "openai_response_id",
  "openai_reasoning_item",
]);

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const isReplayArgument = (key: string, value: unknown): boolean =>
  REPLAY_ARGUMENTS.has(key) ||
  (key === "google" && isObject(value) && isObject(value.native_part));

const without = (
  value: Record<string, unknown>,
  drop: (key: string, value: unknown) => boolean,
) =>
  Object.fromEntries(
    Object.entries(value).filter(([key, item]) => !drop(key, item)),
  );

/** A content part with only what the model itself wrote or read in a tool call. */
export function trainingToolPart<T extends { type: string }>(part: T): T {
  if (part.type !== "tool-call") return part;
  const { args, result, toolName } = part as T & {
    args?: unknown;
    result?: unknown;
    toolName?: string;
  };
  const clean: Record<string, unknown> = { ...part };
  if (
    isObject(args) &&
    Object.entries(args).some(([key, value]) => isReplayArgument(key, value))
  ) {
    clean.args = without(args, isReplayArgument);
    clean.argsText = undefined;
  }
  if (isObject(result) && typeof result.image_b64 === "string") {
    clean.result = without(result, (key) => key === "image_b64");
  } else if (IMAGE_SENTINEL_TOOLS.has(toolName ?? "") && isSandboxToolResult(result)) {
    clean.result = result.text;
  }
  return clean as T;
}
