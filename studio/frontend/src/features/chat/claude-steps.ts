// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sha256Hex } from "./utils/chat-attachment-events.ts";

type Block = { type?: unknown; id?: unknown; text?: string };

type Nudge = { blocks: Block[]; text: string; prompt: string };
type ClaudeStep = Block[] | { blocks: Block[]; partial?: string; nudges?: Nudge[] };
export type ClaudeSteps = Record<string, ClaudeStep>;

const isCall = (block: Block): boolean =>
  block.type === "tool_use" && typeof block.id === "string";

export function withClaudeStep(
  steps: ClaudeSteps | undefined,
  extraContent: unknown,
  partial?: string,
): ClaudeSteps | undefined {
  const native = (extraContent as { anthropic?: { content?: Block[]; nudges?: Nudge[] } } | undefined)?.anthropic;
  const blocks = native?.content;
  if (!Array.isArray(blocks)) return steps;
  const nudges = native?.nudges;
  const first = blocks.find(isCall);
  if (!first || (!partial && !nudges?.length && blocks.every(isCall))) return steps;
  // The backend fills in a call's arguments from its card.
  const kept = blocks.map((block) => (isCall(block) ? { type: block.type, id: block.id } : block));
  const step = partial || nudges?.length ? { blocks: kept, partial, nudges } : kept;
  return { ...steps, [first.id as string]: step };
}

export function claudeStepFor(metadata: unknown, callIds: string[]): ClaudeStep | undefined {
  const steps = (metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined)?.custom?.claudeSteps;
  const ids = callIds.map((id) => id.split(":", 1)[0]);
  const step = steps?.[ids[0]];
  const blocks = Array.isArray(step) ? step : step?.blocks;
  if (!Array.isArray(blocks)) return;
  const calls = blocks.filter(isCall);
  if (calls.length === ids.length && calls.every((block, i) => block.id === ids[i])) return step;
}

export function withoutClaudeSteps<T>(metadata: T): T {
  const custom = (metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined)?.custom;
  return custom?.claudeSteps ? { ...metadata, custom: { ...custom, claudeSteps: undefined, claudeParent: undefined } } : metadata;
}

// Live and recovered cards add different suffixes to a call's id; Claude sees neither.
const withoutIdSuffix = (key: string, value: unknown): unknown =>
  (key === "id" || key === "tool_call_id") && typeof value === "string" ? value.split(":", 1)[0] : value;

/** Hash of all that is sent before each turn, and last of the whole history. Empty when hashing fails: no steps replay. */
export async function claudeParents(turns: readonly unknown[], connection: string, model: string): Promise<string[]> {
  try {
    const parents = [await sha256Hex(JSON.stringify([connection, model]))];
    for (const turn of turns) {
      parents.push(await sha256Hex(parents[parents.length - 1] + JSON.stringify(turn, withoutIdSuffix)));
    }
    return parents;
  } catch {
    return [];
  }
}
