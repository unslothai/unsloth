// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports -- this file is in the startup cycle; the chat barrel closes it.
import {
  type DisplayVisibility,
  defaultOpenFor,
} from "@/features/chat/utils/display-visibility";

interface ToolActivityTransition {
  currentOpen: boolean;
  visibility: DisplayVisibility;
  previousVisibility: DisplayVisibility;
  isRunning: boolean;
  hasText: boolean;
  override?: boolean | null;
  /** True when the underlying tool work was replaced (regenerate, retry, session restore);
   *  hand-set state belonging to the old work is stale and must be dropped. */
  intentChanged?: boolean;
}

/** Changing the setting re-applies it to every card; auto closes a hand-set card once text starts.
 *  Activity flips (a new call appending, a call finishing) must NOT discard hand-set state:
 *  that is what made hand-expanded groups collapse when the next command completed. */
export function resolveToolActivityOpen({
  currentOpen,
  visibility,
  previousVisibility,
  isRunning,
  hasText,
  intentChanged = false,
  override = null,
}: ToolActivityTransition) {
  if (visibility !== previousVisibility || intentChanged) {
    // A replaced work or a new setting starts where the setting puts it.
    return defaultOpenFor(visibility, isRunning);
  }
  if (override !== null) {
    return override;
  }
  // Only auto keeps moving on its own; the other two stay where the user last put them.
  if (visibility !== "auto") {
    return currentOpen;
  }
  if (isRunning) {
    return true;
  }
  if (hasText) {
    return false;
  }
  return currentOpen;
}

export interface ToolActivityPreferenceState {
  visibility: DisplayVisibility;
  active: boolean;
  override: boolean | null;
  /** Stable identity of the underlying tool work (message + first child + generation).
   *  Changes only when the work is replaced (regenerate, retry, restore), never on appends. */
  intentKey?: string;
}

/** A setting change hands the card back; a replaced card (intentKey change) drops hand-set
 *  state. Activity flips keep it: hand-expanded groups must survive the next call appending. */
export function syncToolActivityPreference(
  current: ToolActivityPreferenceState,
  visibility: DisplayVisibility,
  active: boolean,
  intentKey?: string,
): ToolActivityPreferenceState {
  const intentChanged = isReplacedWork(current.intentKey, intentKey);
  // The stored key must track the incoming one even when the change is not a
  // replacement (e.g. a key gaining its generation suffix): otherwise a later
  // regenerate that only moves the suffix compares against a stale key and is
  // misread as "same work", keeping hand state across a replaced work.
  if (
    current.visibility === visibility &&
    current.active === active &&
    current.intentKey === intentKey
  ) {
    return current;
  }
  const kept = current.visibility === visibility && !intentChanged;
  return {
    visibility,
    active,
    override: kept ? current.override : null,
    intentKey,
  };
}

export function toolActivityOpen(state: ToolActivityPreferenceState): boolean {
  return state.override ?? defaultOpenFor(state.visibility, state.active);
}

/** Session-scoped memory of explicit user intent (open/closed hand toggles).
 *
 *  Component state dies on the lifecycle events that caused the collapse bugs:
 *  wrapping single calls into a group remounts the cards, and re-renders can
 *  replace a card's element. Keeping explicit intent here (keyed by the same
 *  stable identity as `intentKey`) lets a remount or wrap re-find what the user
 *  chose. Derived open state is never stored. Entries are forgotten when the
 *  underlying tool work is replaced (regenerate/retry/restore). */
const toolIntentStore = new Map<string, boolean>();
const INTENT_STORE_CAP = 512;

export function rememberToolIntent(
  key: string | undefined | null,
  open: boolean,
): void {
  if (!key) return;
  toolIntentStore.set(key, open);
  // Bound the session map: oldest insertion evicted first. Hand-set intent older
  // than 512 toggles is not worth a leak in a long-running session.
  while (toolIntentStore.size > INTENT_STORE_CAP) {
    const oldest = toolIntentStore.keys().next().value;
    if (oldest === undefined) break;
    toolIntentStore.delete(oldest);
  }
}

/** Carry hand-set intent from a previous key to a new key that identifies the
 *  same work (e.g. a generation suffix landing after first render). Inert for
 *  replacement (the caller forgets the old entry), equal keys, or undefined. */
export function carryIntentOver(
  previous: string | undefined,
  next: string | undefined,
): void {
  if (previous === undefined || next === undefined) return;
  if (previous === next) return;
  if (isReplacedWork(previous, next)) return;
  const stored = toolIntentStore.get(previous);
  if (stored === undefined) return;
  toolIntentStore.delete(previous);
  toolIntentStore.set(next, stored);
}

/** True when `next` identifies replaced tool work: both keys present and different,
 *  ignoring a key merely gaining its generation suffix (generation can land after
 *  first render; that is the same work becoming identifiable, not a replacement). */
export function isReplacedWork(
  previous: string | undefined,
  next: string | undefined,
): boolean {
  if (previous === undefined || next === undefined) return false;
  if (previous === next) return false;
  return !(previous.endsWith(":") && next.startsWith(previous));
}

export function recallToolIntent(
  key: string | undefined | null,
): boolean | null {
  if (!key) return null;
  return toolIntentStore.get(key) ?? null;
}

export function forgetToolIntent(key: string | undefined | null): void {
  if (key) toolIntentStore.delete(key);
}
