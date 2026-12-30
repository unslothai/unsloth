// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Block = { type?: unknown; id?: unknown; text?: string };

type Nudge = { blocks: Block[]; text: string; prompt: string };
type ClaudeStep =
  | Block[]
  | { blocks: Block[]; partial?: string; nudges?: Nudge[] };
export type ClaudeSteps = Record<string, ClaudeStep>;

const isCall = (block: Block): boolean =>
  block.type === "tool_use" && typeof block.id === "string";

export function withClaudeStep(
  steps: ClaudeSteps | undefined,
  extraContent: unknown,
  partial?: string,
): ClaudeSteps | undefined {
  const native = (
    extraContent as
      | { anthropic?: { content?: Block[]; nudges?: Nudge[] } }
      | undefined
  )?.anthropic;
  const blocks = native?.content;
  if (!Array.isArray(blocks)) return steps;
  const nudges = native?.nudges;
  const first = blocks.find(isCall);
  if (!first || (!partial && !nudges?.length && blocks.every(isCall)))
    return steps;
  // The backend fills in a call's arguments from its card.
  const kept = blocks.map((block) =>
    isCall(block) ? { type: block.type, id: block.id } : block,
  );
  const step =
    partial || nudges?.length ? { blocks: kept, partial, nudges } : kept;
  return { ...steps, [first.id as string]: step };
}

export function claudeStepFor(
  metadata: unknown,
  callIds: string[],
): ClaudeStep | undefined {
  const steps = (
    metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined
  )?.custom?.claudeSteps;
  if (!steps) return;
  const ids = callIds.map((id) => id.split(":", 1)[0]);
  const step = steps[ids[0]];
  const blocks = Array.isArray(step) ? step : step?.blocks;
  if (
    !Array.isArray(blocks) ||
    !blocks.every((block) => block && typeof block.type === "string")
  )
    return;
  const calls = blocks.filter(isCall);
  if (
    calls.length === ids.length &&
    calls.every((block, i) => block.id === ids[i])
  )
    return step;
}

export function withoutClaudeSteps<T>(metadata: T): T {
  const custom = (
    metadata as { custom?: { claudeSteps?: ClaudeSteps } } | undefined
  )?.custom;
  return custom?.claudeSteps
    ? {
        ...metadata,
        custom: { ...custom, claudeSteps: undefined, claudeParent: undefined },
      }
    : metadata;
}

// A missing or changed prefix always falls back to ordinary text and tool history.
export async function claudeParents(
  messages: readonly {
    id: string;
    role: string;
    content: unknown;
    metadata?: unknown;
    attachments?: unknown;
  }[],
  thread: string | undefined,
  connection: string | undefined,
  model: string,
): Promise<string[]> {
  if (!thread || !connection || !globalThis.crypto?.subtle) return [];
  const parents: string[] = [];
  let previous = JSON.stringify([1, thread, connection, model]);
  const encoder = new TextEncoder();
  try {
    for (const message of messages) {
      parents.push(previous);
      const custom = (message.metadata as { custom?: Record<string, unknown> })
        ?.custom;
      const bytes = encoder.encode(
        JSON.stringify([
          previous,
          message.id,
          message.role,
          custom?.revision ?? 0,
          message.content,
          message.attachments,
          custom?.compactionMarkers,
          custom?.providerCompaction,
        ]),
      );
      const hash = await crypto.subtle.digest("SHA-256", bytes);
      previous = Array.from(new Uint8Array(hash), (x) =>
        x.toString(16).padStart(2, "0"),
      ).join("");
    }
    parents.push(previous);
    return parents;
  } catch {
    return [];
  }
}
