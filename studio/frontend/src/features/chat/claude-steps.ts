// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Block = { type?: unknown; id?: unknown };

/** What Claude wrote in each tool step, signed thinking included, by the id of the step's first call. */
export type ClaudeSteps = Record<string, Block[]>;

const isCall = (block: Block): boolean =>
  block.type === "tool_use" && typeof block.id === "string";

export function withClaudeStep(
  steps: ClaudeSteps | undefined,
  extraContent: unknown,
): ClaudeSteps | undefined {
  const blocks = (extraContent as { anthropic?: { content?: Block[] } } | undefined)?.anthropic?.content;
  if (!Array.isArray(blocks)) return steps;
  const first = blocks.find(isCall);
  if (!first || blocks.every(isCall)) return steps;
  // The backend fills in a call's arguments from its card.
  const kept = blocks.map((block) => (isCall(block) ? { type: block.type, id: block.id } : block));
  return { ...steps, [first.id as string]: kept };
}

export function claudeStepFor(metadata: unknown, callIds: string[]): Block[] | undefined {
  const steps = (metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined)?.custom?.claudeSteps;
  return Object.values(steps ?? {}).find((blocks) =>
    blocks.some(
      (block) => isCall(block) && callIds.some((id) => id === block.id || id.startsWith(`${block.id}:`)),
    ),
  );
}

export function withoutClaudeSteps<T>(metadata: T): T {
  const custom = (metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined)?.custom;
  return custom?.claudeSteps ? { ...metadata, custom: { ...custom, claudeSteps: undefined } } : metadata;
}
