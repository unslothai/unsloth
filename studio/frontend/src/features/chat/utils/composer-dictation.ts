// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { StudioDictationSession } from "../adapters/studio-web-speech-dictation-adapter.ts";
import { stopActiveSpeech } from "../voice/active-speech.ts";
import {
  composerDraftKey,
  latestDraft,
  publishDraft,
  writeComposerDraft,
} from "./composer-draft.ts";

const sessions = new Map<string, StudioDictationSession>();
const chats = new Map<string, string>();

export const NEW_CHAT_KEY = "";

type RecordingMark = "recording" | "paused";
let marks: ReadonlyMap<string, RecordingMark> = new Map();
const markListeners = new Set<() => void>();

function updateMarks(): void {
  const next = new Map<string, RecordingMark>();
  for (const [composerId, session] of sessions) {
    const phase = session.progress?.get().phase;
    if (phase === "recording" || phase === "paused") {
      next.set(chats.get(composerId) ?? NEW_CHAT_KEY, phase);
    }
  }
  if (
    next.size === marks.size &&
    [...next].every(([chat, mark]) => marks.get(chat) === mark)
  ) {
    return;
  }
  marks = next;
  for (const listener of [...markListeners]) listener();
}

export function subscribeRecordingChats(listener: () => void): () => void {
  markListeners.add(listener);
  return () => markListeners.delete(listener);
}

export function recordingChats(): ReadonlyMap<string, RecordingMark> {
  return marks;
}

export function bindDictation(
  composerId: string,
  session: StudioDictationSession,
  chatId: string = NEW_CHAT_KEY,
): void {
  sessions.set(composerId, session);
  chats.set(composerId, chatId);
  session.progress?.subscribe(updateMarks);
  session.onEnd?.(() => {
    if (sessions.get(composerId) !== session) return;
    sessions.delete(composerId);
    chats.delete(composerId);
    updateMarks();
  });
  updateMarks();
}

// A new chat can reopen as another composer, so its text goes to the draft.
export function returnToDictation(composerId: string, isNewChat: boolean): void {
  const session = sessions.get(composerId);
  if (session) {
    if (session.progress?.get().phase !== "paused") return;
    stopActiveSpeech();
    session.resume?.();
    return;
  }
  if (!isNewChat) return;
  for (const [id, other] of sessions) {
    if (
      chats.get(id) === NEW_CHAT_KEY &&
      other.progress?.get().phase === "paused"
    ) {
      void other.stop();
    }
  }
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

export function appendTranscript(text: string, transcript: string): string {
  if (!text || !transcript) return text || transcript;
  return `${text}${text.endsWith(" ") ? "" : " "}${transcript}`;
}

interface DictationOrigin {
  composerId: string;
  draftKey: string;
}

function deliver(origin: DictationOrigin, transcript: string): void {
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

// Reopening a chat restores its saved draft over the runtime composer's text.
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
