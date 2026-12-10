// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// A run sent to a character's own model: who may be tried, and what the chat says when they cannot answer.

import { getLocale, translate, type TranslationKey } from "@/i18n";
import { toast } from "@/lib/toast";
import type { AbsentReason, Presence } from "./model-binding";
import { characterPresence, clearUnreachable, connectionNameOf, markUnreachable } from "./model-presence";
import type { Character } from "./types";

/** A speaker's presence when a run is about to be sent to them. One whose endpoint failed a moment ago
 *  is tried again: rounds pass them over, but being asked is the way back in. */
export function speakerPresenceForRun(character: Character): Presence {
  const presence = characterPresence(character);
  return presence.kind === "absent" && presence.reason === "unreachable"
    ? { kind: "bound", checkpoint: presence.checkpoint, binding: presence.binding }
    : presence;
}

const ABSENT_TEXT: Record<AbsentReason, TranslationKey> = {
  "connections-disabled": "characters.chat.absentConnectionsDisabled",
  "connection-missing": "characters.chat.absentConnectionMissing",
  "missing-api-key": "characters.chat.absentMissingApiKey",
  unreachable: "characters.chat.absentUnreachable",
};

export function absentReasonText(name: string, reason: AbsentReason): string {
  return translate(ABSENT_TEXT[reason], { name }, getLocale());
}

/** What the chat says when a bound character is asked to speak and their model is not available. */
export function absentSpeakerNotice(
  character: Pick<Character, "name">,
  presence: Extract<Presence, { kind: "absent" }>,
): { title: string; description: string } {
  return {
    title: translate("characters.chat.absentTitle", { name: character.name }, getLocale()),
    description: absentReasonText(character.name, presence.reason),
  };
}

interface BoundRun {
  name: string;
  checkpoint: string;
  modelId: string;
}

// Keyed by the run's own abort signal, which the adapter and its wrapper share.
const boundRuns = new WeakMap<AbortSignal, BoundRun>();

export function noteBoundRunStarted(signal: AbortSignal, character: Character, checkpoint: string): void {
  boundRuns.set(signal, { name: character.name, checkpoint, modelId: character.modelBinding?.modelId ?? "" });
}

export function noteBoundRunSucceeded(signal: AbortSignal): void {
  const run = boundRuns.get(signal);
  if (!run) return;
  boundRuns.delete(signal);
  clearUnreachable(run.checkpoint);
}

/** The speaker's own model failed to answer: say who, and let the next rounds go on without them. */
export function noteBoundRunFailed(signal: AbortSignal): void {
  const run = boundRuns.get(signal);
  if (!run) return;
  boundRuns.delete(signal);
  markUnreachable(run.checkpoint);
  toast.error(translate("characters.chat.noAnswerTitle", { name: run.name }, getLocale()), {
    description: translate(
      "characters.chat.noAnswer",
      { name: run.name, model: run.modelId, connection: connectionNameOf(run.checkpoint) ?? "" },
      getLocale(),
    ),
  });
}
