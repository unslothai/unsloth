// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface DictationOutcome {
  transcript: boolean;
  clip: File | null;
  /** Transcript may be partial. */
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

export function currentDictationOutcome(): Readonly<DictationOutcome> {
  return current;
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
