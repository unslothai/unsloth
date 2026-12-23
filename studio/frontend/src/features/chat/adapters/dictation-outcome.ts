// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Read by the recording bar once the session ends; composer text can't tell what it produced. */
export interface DictationOutcome {
  transcript: boolean;
  clip: File | null;
  /** The transcript may still be partial, since both engines publish what did transcribe. */
  failed: boolean;
}

const nothing = (): DictationOutcome => ({ transcript: false, clip: null, failed: false });
let current = nothing();

export function beginDictationSession(): DictationOutcome {
  current = nothing();
  return current;
}

export function focusDictationOutcome(outcome: DictationOutcome): void {
  current = outcome;
}

export function dictationProducedClip(): File | null {
  return current.clip;
}

export function dictationProducedTranscript(): boolean {
  return current.transcript;
}

export function dictationFailed(): boolean {
  return current.failed;
}
