// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { parseExternalModelId } from "@/features/chat/external-providers";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { resolveExternalRouting } from "@/features/chat/utils/chat-title";
import { absentIds, presenceOf, UNREACHABLE_MS, type Presence } from "./model-binding";
import type { Character } from "./types";

type Bound = Pick<Character, "id" | "modelBinding">;

/** Bound endpoints that did not answer, by checkpoint, and until when rounds go on without them. */
const useUnreachable = create<{ until: Record<string, number> }>(() => ({ until: {} }));

function prune(): void {
  const now = Date.now();
  const { until } = useUnreachable.getState();
  const kept = Object.fromEntries(Object.entries(until).filter(([, mark]) => now < mark));
  if (Object.keys(kept).length !== Object.keys(until).length) useUnreachable.setState({ until: kept });
}

/** A bound endpoint failed to answer: its character sits out the next rounds, then is tried again. */
export function markUnreachable(checkpoint: string): void {
  useUnreachable.setState(({ until }) => ({ until: { ...until, [checkpoint]: Date.now() + UNREACHABLE_MS } }));
  // The chip shows them back without waiting for another render.
  window.setTimeout(prune, UNREACHABLE_MS + 50);
}

/** The endpoint answered, or the user asked the character by name: nothing is held against it. */
export function clearUnreachable(checkpoint: string): void {
  const { until } = useUnreachable.getState();
  if (!(checkpoint in until)) return;
  useUnreachable.setState({ until: Object.fromEntries(Object.entries(until).filter(([key]) => key !== checkpoint)) });
}

function refused(checkpoint: string) {
  const routing = resolveExternalRouting(checkpoint);
  return routing.kind === "unavailable" ? routing.reason : null;
}

/** Whether a character speaks through the chat's model, its own, or cannot speak right now. */
export function characterPresence(character: Bound | null | undefined): Presence {
  return presenceOf(character, refused, useUnreachable.getState().until);
}

export function absentCast(cast: readonly Bound[]): Set<string> {
  return absentIds(cast, characterPresence);
}

/** characterPresence, kept current as connections change or an endpoint comes back. */
export function useCharacterPresence(character: Bound | null | undefined): Presence {
  // Read for the subscription; the routing check reads the same settings itself.
  useExternalProvidersStore((s) => s.providers);
  useExternalProvidersStore((s) => s.connectionsEnabled);
  const until = useUnreachable((s) => s.until);
  return presenceOf(character, refused, until);
}

/** Every cast member's presence by id, kept current like useCharacterPresence. */
export function useCastPresence(cast: readonly Bound[]): Map<string, Presence> {
  useExternalProvidersStore((s) => s.providers);
  useExternalProvidersStore((s) => s.connectionsEnabled);
  const until = useUnreachable((s) => s.until);
  return new Map(cast.map((character) => [character.id, presenceOf(character, refused, until)]));
}

/** The connection's display name for a bound checkpoint, or null once the connection is gone. */
export function connectionNameOf(checkpoint: string): string | null {
  const parsed = parseExternalModelId(checkpoint);
  if (!parsed) return null;
  return useExternalProvidersStore.getState().providers.find((p) => p.id === parsed.providerId)?.name ?? null;
}
