// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

let goOn: (() => unknown) | null = null;

/** Registers the open chat's reply that stopped at the limit; returns its removal. */
export function offerStoppedReply(resume: () => unknown): () => void {
  goOn = resume;
  return () => {
    if (goOn === resume) goOn = null;
  };
}

export const continueStoppedReply = () => goOn?.();
