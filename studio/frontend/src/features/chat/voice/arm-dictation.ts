// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface ArmDictation {
  busy: () => boolean;
  wanted: () => boolean;
  start: () => void;
  subscribe: (listener: () => void) => () => void;
}

// Starts dictation once the previous session lets go of the composer: a capped retry gave up while it was still in STT.
export function armDictationWhenFree(arm: ArmDictation): () => void {
  if (!arm.wanted()) return () => {};
  if (!arm.busy()) {
    arm.start();
    return () => {};
  }
  let done = false;
  let unsubscribe = () => {};
  const cancel = () => {
    if (done) return;
    done = true;
    unsubscribe();
  };
  unsubscribe = arm.subscribe(() => {
    if (done) return;
    if (!arm.wanted()) {
      cancel();
      return;
    }
    if (arm.busy()) return;
    cancel();
    arm.start();
  });
  return cancel;
}
