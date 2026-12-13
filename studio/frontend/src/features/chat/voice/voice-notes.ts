// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Kept apart from the phrase banks: the chat adapter needs these at startup, the banks only in voice mode.

export type FillerClass = "minimal" | "task" | "question" | "creative" | "fix";

export interface FillerDecision {
  say: boolean;
  cls: FillerClass | "none";
  phrase: string;
  logId?: string | null;
}

export function fillerSystemNote(phrase: string): string {
  return (
    `Voice mode: while you were thinking, the assistant already said aloud: "${phrase}" ` +
    "Continue naturally from that, as the same speaker. Do not repeat it. " +
    "If you cannot do what was asked, say so plainly after it."
  );
}

export function replaceSystemNote(): string {
  return (
    "Voice mode: the user interrupted to cancel what they had asked and change direction. " +
    "Answer only their latest message; do not carry on with or refer back to the withdrawn ask."
  );
}

// Set by the voice loop at submit, read once by the run on the voice turn's thread as it builds its request.
let pendingFiller: FillerDecision | null = null;
let pendingReplace = false;
// The thread the voice turn submits on (null: a chat not created yet); a run on another thread leaves the notes.
let pendingThreadId: string | null = null;

// Every async step of a voice turn captures this first and drops its result once it has moved on.
let notesEpoch = 0;

export function voiceNotesEpoch(): number {
  return notesEpoch;
}

export function clearPendingVoiceNotes(): void {
  pendingFiller = null;
  pendingReplace = false;
  notesEpoch += 1;
}

export function setPendingReplace(
  replace: boolean,
  threadId: string | null = null,
): void {
  pendingReplace = replace;
  if (replace) pendingThreadId = threadId;
}

export function setPendingFiller(
  decision: FillerDecision | null,
  threadId: string | null = null,
): void {
  pendingFiller = decision?.say ? decision : null;
  if (pendingFiller) pendingThreadId = threadId;
}

/** Whether a run on `runThreadId` is the voice turn the notes were set for. */
export function voiceNotesFor(
  runThreadId: string | undefined,
  onActiveThread: boolean,
): boolean {
  return pendingThreadId === null
    ? onActiveThread
    : pendingThreadId === runThreadId;
}

export function consumePendingReplace(
  runThreadId?: string,
  onActiveThread = true,
): boolean {
  if (!pendingReplace || !voiceNotesFor(runThreadId, onActiveThread))
    return false;
  pendingReplace = false;
  return true;
}

export function consumePendingFiller(
  runThreadId?: string,
  onActiveThread = true,
): FillerDecision | null {
  if (!pendingFiller || !voiceNotesFor(runThreadId, onActiveThread))
    return null;
  const d = pendingFiller;
  pendingFiller = null;
  return d;
}
