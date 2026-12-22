// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Read by the recording bar once the session ends; composer text can't tell what it produced. */
export interface DictationOutcome {
  transcript: boolean;
  clip: File | null;
  failed: boolean;
}

// Readers see the newest session; one still transcribing for a chat the user left marks its own.
let current: DictationOutcome = { transcript: false, clip: null, failed: false };

export function beginDictationSession(): DictationOutcome {
  current = { transcript: false, clip: null, failed: false };
  return current;
}

export function markDictationClip(file: File, outcome = current): void {
  outcome.clip = file;
}

export function dictationProducedClip(): File | null {
  return current.clip;
}

export function markDictationTranscript(outcome = current): void {
  outcome.transcript = true;
}

export function dictationProducedTranscript(): boolean {
  return current.transcript;
}

/** Text may be partial rather than absent, since both engines publish what did transcribe. */
export function markDictationFailed(outcome = current): void {
  outcome.failed = true;
}

export function clearDictationFailed(outcome: DictationOutcome): void {
  outcome.failed = false;
}

export function dictationFailed(): boolean {
  return current.failed;
}
