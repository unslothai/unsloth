// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
  if (!steps) return;
  const ids = callIds.map((id) => id.split(":", 1)[0]);
  for (const id of ids) {
    const step = steps[id];
    if (Array.isArray(step) || Array.isArray(step?.blocks)) return step;
  }
  // A stopped parallel step may have a result only for a later call.
  return Object.values(steps).find((step) =>
    (Array.isArray(step) ? step : step.blocks).some(
      (block) => isCall(block) && ids.includes(block.id as string),
    ),
  );
}

export function withoutClaudeSteps<T>(metadata: T): T {
  const custom = (metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined)?.custom;
  return custom?.claudeSteps ? { ...metadata, custom: { ...custom, claudeSteps: undefined } } : metadata;
}
