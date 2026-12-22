// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { buildExternalModelId, isExternalModelId } from "./external-providers.ts";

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

/** A reply rebuilt from its server run names the connection apart from the model. */
function detailsModelId(details: Record<string, unknown> | undefined): string | undefined {
  const modelId = text(details?.modelId);
  const providerId = text(details?.providerId);
  return modelId && providerId && !isExternalModelId(modelId)
    ? buildExternalModelId(providerId, modelId)
    : modelId;
}

/** Older replies fall back to their response details or context usage. */
export function messageModelStamp(message: MessageLike): ModelStamp | null {
  const custom = record(record(message.metadata)?.custom);
  if (!custom) return null;
  const stamp = record(custom.modelStamp);
  const details = record(custom.responseDetails);
  const modelId =
    text(stamp?.modelId) ??
    detailsModelId(details) ??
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

export type ReplyModel = { name: string; quant?: string };

/** The details sheet's name and the GGUF quant; audio replies have only a stamp. */
export function replyModel(message: MessageLike): ReplyModel | undefined {
  const details = record(record(record(message.metadata)?.custom)?.responseDetails);
  const stamp = messageModelStamp(message);
  const name = (
    text(details?.modelLabel) ??
    text(details?.responseModelId) ??
    stamp?.label ??
    stamp?.modelId
  )?.trim();
  if (!name) return undefined;
  const quant = stamp?.ggufVariant?.trim();
  if (!quant || name.toLowerCase().includes(quant.toLowerCase())) return { name };
  // The quant already says it is a GGUF.
  return { name: name.replace(/-GGUF$/i, "") || name, quant };
}

export function sameModel(a: ModelStamp, b: ModelStamp): boolean {
  if (a.modelId !== b.modelId) return false;
  return (
    !a.ggufVariant ||
    !b.ggufVariant ||
    a.ggufVariant.toLowerCase() === b.ggufVariant.toLowerCase()
  );
}

const cache = new WeakMap<readonly MessageLike[], Map<string, ModelSwitch>>();
const stampOfMessage = new WeakMap<MessageLike, ModelStamp>();
// Interned so per-chunk rebuilds return the same object and captions do not re-render.
const internedStamps = new Map<string, ModelStamp>();
const internedSwitches = new Map<string, ModelSwitch>();

const stampKey = (stamp: ModelStamp) =>
  [
    stamp.modelId,
    stamp.ggufVariant,
    stamp.label,
    stamp.providerType,
    stamp.providerName,
  ].join("\u0000");

function stampOf(message: MessageLike): ModelStamp | null {
  const known = stampOfMessage.get(message);
  if (known) return known;
  const fresh = messageModelStamp(message);
  // Not cached while missing: a reply that has not streamed yet may still be the same object.
  if (!fresh) return null;
  const key = stampKey(fresh);
  const stamp = internedStamps.get(key) ?? fresh;
  internedStamps.set(key, stamp);
  stampOfMessage.set(message, stamp);
  return stamp;
}

function switchOf(from: ModelStamp, to: ModelStamp): ModelSwitch {
  const key = `${stampKey(from)}\u0001${stampKey(to)}`;
  const known = internedSwitches.get(key);
  if (known) return known;
  const created = { from, to };
  internedSwitches.set(key, created);
  return created;
}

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
    const stamp = stampOf(message);
    if (!stamp) continue;
    if (previous && prompt && !sameModel(previous, stamp))
      rows.set(prompt, switchOf(previous, stamp));
    previous = stamp;
    prompt = null;
  }
  cache.set(messages, rows);
  return rows;
}
