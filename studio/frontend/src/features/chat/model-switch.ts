// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The model a reply was generated with, written from its first streamed chunk. */
export type ModelStamp = {
  modelId: string;
  ggufVariant?: string;
  label?: string;
  providerType?: string;
  providerName?: string;
};

export type ModelSwitch = { from: ModelStamp; to: ModelStamp };

type MessageLike = {
  id: string;
  role: string;
  metadata?: { custom?: unknown } | unknown;
};

const text = (value: unknown) =>
  typeof value === "string" && value.trim() ? value : undefined;

function record(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object"
    ? (value as Record<string, unknown>)
    : undefined;
}

/** Replies from before the stamp carry the model in their response details or context usage. */
export function messageModelStamp(message: MessageLike): ModelStamp | null {
  const custom = record(record(message.metadata)?.custom);
  if (!custom) return null;
  const stamp = record(custom.modelStamp);
  const details = record(custom.responseDetails);
  const modelId =
    text(stamp?.modelId) ??
    text(details?.modelId) ??
    text(record(custom.contextUsage)?.modelId);
  if (!modelId) return null;
  const ggufVariant = text(stamp?.ggufVariant);
  const label = text(stamp?.label) ?? text(details?.modelLabel);
  const providerType = text(stamp?.providerType) ?? text(details?.providerType);
  const providerName = text(stamp?.providerName) ?? text(details?.providerName);
  return {
    modelId,
    ...(ggufVariant ? { ggufVariant } : {}),
    ...(label ? { label } : {}),
    ...(providerType ? { providerType } : {}),
    ...(providerName ? { providerName } : {}),
  };
}

/** A quant is compared only when both replies recorded one. */
export function sameModel(a: ModelStamp, b: ModelStamp): boolean {
  if (a.modelId !== b.modelId) return false;
  return (
    !a.ggufVariant ||
    !b.ggufVariant ||
    a.ggufVariant.toLowerCase() === b.ggufVariant.toLowerCase()
  );
}

const cache = new WeakMap<readonly MessageLike[], Map<string, ModelSwitch>>();

/** Keyed by the user message whose reply moved to another model than the reply before it. */
export function modelSwitchRows(
  messages: readonly MessageLike[],
): Map<string, ModelSwitch> {
  const cached = cache.get(messages);
  if (cached) return cached;
  const rows = new Map<string, ModelSwitch>();
  let previous: ModelStamp | null = null;
  let prompt: string | null = null;
  for (const message of messages) {
    if (message.role === "user") {
      prompt = message.id;
      continue;
    }
    if (message.role !== "assistant") continue;
    const stamp = messageModelStamp(message);
    if (!stamp) continue;
    if (previous && prompt && !sameModel(previous, stamp))
      rows.set(prompt, { from: previous, to: stamp });
    previous = stamp;
    prompt = null;
  }
  cache.set(messages, rows);
  return rows;
}
