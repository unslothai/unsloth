// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Which model speaks for a character, free of app state so it can be tested on its own.

import { buildExternalModelId } from "../chat/external-providers.ts";
import type { Character, ModelBinding } from "./types";

/** Why a bound character cannot speak right now. There is no stand-in model: it is simply not here. */
export type AbsentReason = "connections-disabled" | "connection-missing" | "missing-api-key" | "unreachable";

export type Presence =
  /** No binding: the character speaks through whichever model the chat has selected. */
  | { kind: "chat-model" }
  | { kind: "bound"; checkpoint: string; binding: ModelBinding }
  | { kind: "absent"; checkpoint: string; binding: ModelBinding; reason: AbsentReason };

type Bound = Pick<Character, "modelBinding"> | null | undefined;

export function bindingOf(character: Bound): ModelBinding | null {
  const binding = character?.modelBinding;
  return binding?.connectionId && binding.modelId ? binding : null;
}

/** The checkpoint id a bound character's turn is sent to, in the form a picked connection model has. */
export function boundCheckpoint(character: Bound): string | null {
  const binding = bindingOf(character);
  return binding ? buildExternalModelId(binding.connectionId, binding.modelId) : null;
}

/** An endpoint that did not answer is left out of rounds for this long, then tried again. */
export const UNREACHABLE_MS = 60_000;

export function isUnreachable(until: Readonly<Record<string, number>>, checkpoint: string, now: number): boolean {
  const mark = until[checkpoint];
  return mark !== undefined && now < mark;
}

export function presenceOf(
  character: Bound,
  /** Why the connection cannot be used at all, from the app's connection settings. */
  refused: (checkpoint: string) => Exclude<AbsentReason, "unreachable"> | null,
  unreachableUntil: Readonly<Record<string, number>> = {},
  now = Date.now(),
): Presence {
  const binding = bindingOf(character);
  if (!binding) return { kind: "chat-model" };
  const checkpoint = buildExternalModelId(binding.connectionId, binding.modelId);
  const reason = refused(checkpoint) ?? (isUnreachable(unreachableUntil, checkpoint, now) ? "unreachable" : null);
  return reason ? { kind: "absent", checkpoint, binding, reason } : { kind: "bound", checkpoint, binding };
}

/** The cast members who cannot speak right now; a round goes on without them. */
export function absentIds(
  cast: readonly Pick<Character, "id" | "modelBinding">[],
  presence: (character: Pick<Character, "id" | "modelBinding">) => Presence,
): Set<string> {
  return new Set(cast.filter((character) => presence(character).kind === "absent").map((character) => character.id));
}
