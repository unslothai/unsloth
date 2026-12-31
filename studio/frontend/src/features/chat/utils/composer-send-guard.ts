// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type SentTextGuard = {
  readonly texts: readonly string[];
  /** So another thread's identical draft still restores. */
  readonly draftKey: string | null;
  readonly userInputSince: boolean;
  readonly compositionOpen: boolean;
};

export function armSentTextGuard(
  texts: readonly string[],
  draftKey: string | null,
  compositionOpen = true,
): SentTextGuard {
  return {
    texts: texts.filter((text) => text.length > 0),
    draftKey,
    userInputSince: false,
    compositionOpen,
  };
}

export function isGuardRetiringKey(event: {
  key: string;
  metaKey: boolean;
  ctrlKey: boolean;
  altKey?: boolean;
  getModifierState?: (key: "AltGraph") => boolean;
}): boolean {
  const altGraph =
    event.getModifierState?.("AltGraph") === true ||
    (event.ctrlKey && event.altKey === true && event.key.length === 1);
  if (!altGraph && (event.metaKey || event.ctrlKey)) return false;
  if (event.key === "Enter" || event.key === "Escape" || event.key === "Tab") {
    return false;
  }
  return !["Shift", "Control", "Alt", "Meta", "CapsLock"].includes(event.key);
}

export function markSentTextGuardUserInput(
  guard: SentTextGuard | null,
): SentTextGuard | null {
  if (guard === null || guard.userInputSince) return guard;
  return { ...guard, userInputSince: true };
}

export function sentTextGuardBlocksDraft(
  guard: SentTextGuard | null,
  draft: string,
  draftKey: string | null,
): boolean {
  if (guard === null) return false;
  return guard.draftKey === draftKey && guard.texts.includes(draft);
}

export function applySentTextGuard(
  guard: SentTextGuard | null,
  write: {
    value: string;
    replacesText: boolean;
    isDeliberate: boolean;
    isComposition: boolean;
    composerIsEmpty: boolean;
  },
): { accept: boolean; guard: SentTextGuard | null } {
  if (guard === null) return { accept: true, guard: null };
  if (write.isDeliberate) return { accept: true, guard: null };
  if (write.isComposition && !guard.compositionOpen) {
    return { accept: true, guard: null };
  }
  // Equality alone would swallow retries.
  if (guard.texts.includes(write.value)) {
    if (guard.userInputSince) return { accept: true, guard: null };
    return { accept: false, guard };
  }
  if (write.replacesText && write.composerIsEmpty) {
    return { accept: false, guard };
  }
  if (write.isComposition && write.composerIsEmpty && !guard.userInputSince) {
    return { accept: false, guard };
  }
  return { accept: true, guard: null };
}
