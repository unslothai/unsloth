// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { StudioDictationSession } from "../adapters/studio-web-speech-dictation-adapter.ts";
import {
  composerDraftKey,
  latestDraft,
  publishDraft,
  writeComposerDraft,
} from "./composer-draft.ts";

interface Recording {
  session: StudioDictationSession;
  chatId: string;
  left?: boolean;
}

const recordings = new Map<string, Recording>();
const markListeners = new Set<() => void>();
const notifyMarks = () => {
  for (const listener of [...markListeners]) listener();
};

export const NEW_CHAT_KEY = "";

export function subscribeRecordingMarks(listener: () => void): () => void {
  markListeners.add(listener);
  return () => markListeners.delete(listener);
}

export function recordingMark(
  chatId: string,
): "recording" | "paused" | undefined {
  let mark: "recording" | "paused" | undefined;
  for (const { session, chatId: recordedIn } of recordings.values()) {
    const phase = session.progress?.get().phase;
    if (recordedIn === chatId && (phase === "recording" || phase === "paused"))
      mark = phase;
  }
  return mark;
}

export function bindDictation(
  composerId: string,
  session: StudioDictationSession,
  chatId: string = NEW_CHAT_KEY,
): void {
  recordings.set(composerId, { session, chatId });
  session.progress?.subscribe(notifyMarks);
  session.onEnd?.(() => {
    if (dictationFor(composerId) !== session) return;
    recordings.delete(composerId);
    notifyMarks();
  });
  notifyMarks();
}

export function returnToDictation(composerId: string, isNewChat: boolean): void {
  const paused = ({ session }: Recording) =>
    session.progress?.get().phase === "paused";
  const own = recordings.get(composerId);
  if (own) {
    if (paused(own)) own.session.resume?.();
  } else if (isNewChat) {
    for (const other of recordings.values()) {
      if (other.chatId === NEW_CHAT_KEY && paused(other))
        void other.session.stop();
    }
  }
}

export function dictationFor(
  composerId: string,
): StudioDictationSession | undefined {
  return recordings.get(composerId)?.session;
}

interface ComposerOnScreen {
  id: string;
  draftKey: () => string | null;
  append: (transcript: string) => void;
}

const SOURCE = Symbol("dictation for a chat the user left");
const onScreen = new Set<ComposerOnScreen>();

export function setDictationComposer(composer: ComposerOnScreen): () => void {
  onScreen.add(composer);
  return () => void onScreen.delete(composer);
}

export function appendTranscript(text: string, transcript: string): string {
  if (!text || !transcript) return text || transcript;
  return `${text}${text.endsWith(" ") ? "" : " "}${transcript}`;
}

function deliver(
  composerId: string,
  draftKey: string,
  transcript: string,
): void {
  const composers = [...onScreen];
  if (!transcript || composers.some(({ id }) => id === composerId)) return;
  const shown = composers.find((composer) => composer.draftKey() === draftKey);
  if (shown) {
    shown.append(transcript);
    return;
  }
  const text = appendTranscript(latestDraft(draftKey), transcript);
  if (draftKey === composerDraftKey("", true))
    publishDraft(text, SOURCE);
  writeComposerDraft(draftKey, text);
}

export function leaveDictation(composerId: string, draftKey: string): void {
  const recording = recordings.get(composerId);
  if (!recording || recording.left) return;
  recording.left = true;
  recording.session.onSpeech((result) => {
    if (result.isFinal !== false)
      deliver(composerId, draftKey, result.transcript);
  });
}
