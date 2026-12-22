// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { StudioDictationSession } from "../adapters/studio-web-speech-dictation-adapter.ts";
import {
  composerDraftKey,
  latestDraft,
  publishDraft,
  writeComposerDraft,
} from "./composer-draft.ts";

// Module level: a recording can finish after its composer is gone.
const sessions = new Map<string, StudioDictationSession>();

export function bindDictation(
  composerId: string,
  session: StudioDictationSession,
): void {
  sessions.set(composerId, session);
  session.onEnd?.(() => {
    if (sessions.get(composerId) === session) sessions.delete(composerId);
  });
}

export function dictationFor(
  composerId: string,
): StudioDictationSession | undefined {
  return sessions.get(composerId);
}

interface ComposerOnScreen {
  id: string;
  draftKey: () => string | null;
  append: (transcript: string) => void;
}

const SOURCE = Symbol("dictation for a chat the user left");
let onScreen: ComposerOnScreen | null = null;

export function setDictationComposer(composer: ComposerOnScreen): () => void {
  onScreen = composer;
  return () => {
    if (onScreen === composer) onScreen = null;
  };
}

/** Joined as assistant-ui joins a transcript to the text already in the composer. */
export function appendTranscript(text: string, transcript: string): string {
  if (!text || !transcript) return text || transcript;
  return `${text}${text.endsWith(" ") ? "" : " "}${transcript}`;
}

interface DictationOrigin {
  composerId: string;
  draftKey: string;
}

function deliver(origin: DictationOrigin, transcript: string): void {
  // Back in that chat: its own composer already got the text.
  if (!transcript || onScreen?.id === origin.composerId) return;
  if (onScreen?.draftKey() === origin.draftKey) {
    onScreen.append(transcript);
    return;
  }
  const text = appendTranscript(latestDraft(origin.draftKey), transcript);
  if (origin.draftKey === composerDraftKey("", true))
    publishDraft(text, SOURCE);
  writeComposerDraft(origin.draftKey, text);
}

const left = new WeakSet<StudioDictationSession>();

/** Puts the transcript in the draft of the chat it was spoken in: reopening a chat restores the
 *  saved draft over the text the runtime's composer received meanwhile. */
export function leaveDictation(
  session: StudioDictationSession,
  origin: DictationOrigin,
): void {
  if (left.has(session)) return;
  left.add(session);
  session.onSpeech((result) => {
    if (result.isFinal !== false) deliver(origin, result.transcript);
  });
}
