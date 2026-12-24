// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Where a chat's document search looks. `moreKbIds` is absent for a single knowledge base. */
export type RagSource =
  | { type: "thread" }
  | { type: "kb"; kbId: string; moreKbIds?: string[] };

export const MAX_PICKED_KNOWLEDGE_BASES = 50;

export function pickedKbIds(source: RagSource): string[] {
  return source.type === "kb"
    ? [...new Set([source.kbId, ...(source.moreKbIds ?? [])])]
    : [];
}

export function ragSourceFor(kbIds: readonly string[]): RagSource {
  const [kbId, ...more] = [...new Set(kbIds)].slice(
    0,
    MAX_PICKED_KNOWLEDGE_BASES,
  );
  if (!kbId) return { type: "thread" };
  return more.length
    ? { type: "kb", kbId, moreKbIds: more }
    : { type: "kb", kbId };
}

/** The picked knowledge bases as a request's `rag_scope` names them. */
export function kbRagScope(source: RagSource): {
  kb_id?: string;
  kb_ids?: string[];
} {
  const ids = pickedKbIds(source);
  if (ids.length === 0) return {};
  return ids.length > 1 ? { kb_id: ids[0], kb_ids: ids } : { kb_id: ids[0] };
}

/** Reads a saved source back; undefined when it is not one. */
export function parseRagSource(
  value: unknown,
  maxIdLength = Number.POSITIVE_INFINITY,
): RagSource | undefined {
  if (typeof value !== "object" || value === null) return undefined;
  const { type, kbId, moreKbIds } = value as Record<string, unknown>;
  if (type === "thread") return { type: "thread" };
  const isId = (id: unknown): id is string =>
    typeof id === "string" && id.length > 0 && id.length <= maxIdLength;
  if (type !== "kb" || !isId(kbId)) return undefined;
  return ragSourceFor([
    kbId,
    ...(Array.isArray(moreKbIds) ? moreKbIds.filter(isId) : []),
  ]);
}
