// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export type ComposerSendShortcut = "enter" | "mod-enter-multiline" | "mod-enter";
export type ComposerFollowUpBehavior = "queue" | "steer";
export type ComposerSubmitIntent = "default" | "opposite";

export type ComposerKeyEvent = {
  key: string;
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
  repeat?: boolean;
  isComposing?: boolean;
  keyCode?: number;
};

// WebKit fires compositionend before the committing keydown (bug 165004).
const IME_COMMIT_KEYDOWN_MS = 500;

/** A plain IME-marked Enter outside composition doesn't block submit (#12137). */
export function imeKeydownBlocksComposerSubmit(
  event: ComposerKeyEvent,
  imeSessionOpen: boolean,
  msSinceCompositionEnd: number,
): boolean {
  return (
    event.key !== "Enter" ||
    event.metaKey ||
    event.ctrlKey ||
    event.repeat === true ||
    imeSessionOpen ||
    msSinceCompositionEnd < IME_COMMIT_KEYDOWN_MS
  );
}

export function enterClosesImeSession(event: {
  key: string;
  nativeEvent: { isComposing?: boolean };
}): boolean {
  return event.key === "Enter" && !event.nativeEvent.isComposing;
}

export type InputImeState = {
  open: boolean;
  endedAt: number;
  commitKeydownSeen: boolean;
};

export function newInputImeState(): InputImeState {
  return { open: false, endedAt: -Infinity, commitKeydownSeen: false };
}

export function resetInputIme(ime: InputImeState) {
  ime.open = false;
  ime.endedAt = -Infinity;
  ime.commitKeydownSeen = false;
}

export function inputImeHandlers(ime: InputImeState) {
  // compositionend may not fire (#5546), so focus changes reset.
  const reset = () => resetInputIme(ime);
  return {
    onFocus: reset,
    onBlur: reset,
    onCompositionStart: () => {
      ime.open = true;
      ime.commitKeydownSeen = false;
    },
    onCompositionEnd: (event: { timeStamp: number }) => {
      ime.open = false;
      ime.endedAt = ime.commitKeydownSeen ? -Infinity : event.timeStamp;
      ime.commitKeydownSeen = false;
    },
    // Safari, Japanese: the first Return picks the candidate, a second one ends the word.
    onKeyUp: (event: { key: string }) => {
      if (event.key === "Enter") ime.commitKeydownSeen = false;
    },
  };
}

export function imeOwnsInputKeydown(
  event: ComposerKeyEvent & {
    timeStamp: number;
    nativeEvent: { isComposing?: boolean };
  },
  ime: InputImeState,
  options?: { modifiedEnterSubmits?: boolean },
): boolean {
  if (event.key === "Enter" && (event.nativeEvent.isComposing || ime.open)) {
    ime.commitKeydownSeen = true;
  }
  const msSinceCompositionEnd = event.timeStamp - ime.endedAt;
  ime.endedAt = -Infinity;
  // A held candidate Enter repeats; never submit it.
  if (event.key === "Enter" && event.repeat) return true;
  if (event.nativeEvent.isComposing) return true;
  if (event.keyCode !== 229) {
    // A candidate Enter can be keyCode 13, so swallow it once.
    const confirmsCandidate = ime.open && event.key === "Enter";
    ime.open = false;
    return confirmsCandidate;
  }
  const candidate = options?.modifiedEnterSubmits
    ? { ...event, metaKey: false, ctrlKey: false }
    : event;
  const open = ime.open;
  if (enterClosesImeSession(event)) ime.open = false;
  return imeKeydownBlocksComposerSubmit(candidate, open, msSinceCompositionEnd);
}

export function composerKeyEventForImeSubmit(
  event: ComposerKeyEvent,
): ComposerKeyEvent {
  return {
    key: event.key,
    metaKey: event.metaKey,
    ctrlKey: event.ctrlKey,
    shiftKey: event.shiftKey,
    altKey: event.altKey,
    repeat: event.repeat,
  };
}

export function effectiveSendShortcut(
  shortcut: ComposerSendShortcut,
  draft?: string | null,
): "enter" | "mod-enter" {
  if (shortcut !== "mod-enter-multiline") return shortcut;
  return draft?.includes("\n") ? "mod-enter" : "enter";
}

export function composerSubmitIntent(
  event: ComposerKeyEvent,
  preference: ComposerSendShortcut,
  draft?: string | null,
): ComposerSubmitIntent | null {
  const shortcut = effectiveSendShortcut(preference, draft);
  if (
    event.key !== "Enter" ||
    event.altKey ||
    event.repeat ||
    event.isComposing ||
    event.keyCode === 229 ||
    (event.metaKey && event.ctrlKey)
  )
    return null;
  const mod = event.metaKey || event.ctrlKey;
  if (shortcut === "mod-enter") {
    return mod ? (event.shiftKey ? "opposite" : "default") : null;
  }
  if (event.shiftKey) return null;
  return mod ? "opposite" : "default";
}

export function composerFollowUpBehavior(
  preference: ComposerFollowUpBehavior,
  intent: ComposerSubmitIntent,
): ComposerFollowUpBehavior {
  if (intent === "default") return preference;
  return preference === "queue" ? "steer" : "queue";
}

export function followUpSubmitIntent(
  preference: ComposerFollowUpBehavior,
  behavior: ComposerFollowUpBehavior,
): ComposerSubmitIntent {
  return preference === behavior ? "default" : "opposite";
}

export function composerShortcutLabels(
  preference: ComposerSendShortcut,
  mac: boolean,
  draft?: string | null,
) {
  const shortcut = effectiveSendShortcut(preference, draft);
  const mod = mac ? "⌘" : "Ctrl+";
  return {
    send: shortcut === "enter" ? "Enter" : `${mod}Enter`,
    opposite:
      shortcut === "enter"
        ? `${mod}Enter`
        : mac
          ? "⇧⌘Enter"
          : "Ctrl+Shift+Enter",
  };
}

export function normalizeComposerPreferences(value: unknown) {
  const saved = value as Record<string, unknown> | null | undefined;
  return {
    plainTextComposer:
      typeof saved?.plainTextComposer === "boolean"
        ? saved.plainTextComposer
        : true,
    showContextWindowUsage:
      typeof saved?.showContextWindowUsage === "boolean"
        ? saved.showContextWindowUsage
        : true,
    sendShortcut: (saved?.sendShortcut === "mod-enter" ||
    saved?.sendShortcut === "mod-enter-multiline"
      ? saved.sendShortcut
      : "enter") as ComposerSendShortcut,
    followUpBehavior:
      saved?.followUpBehavior === "steer"
        ? ("steer" as const)
        : ("queue" as const),
  };
}

export function steeringInsertionIndex(
  items: readonly { dispatched: boolean }[],
  runIndex: number,
) {
  const index = Math.max(0, runIndex);
  return Math.min(items.length, index + (items[index]?.dispatched ? 1 : 0));
}

export type ParkedSendSteerState = {
  behavior: ComposerFollowUpBehavior;
  parkedBehindResponse: boolean;
  otherHoldActive: boolean;
  promptQueueActive: boolean;
  researchActive: boolean;
  threadRunning: boolean;
};

export function parkedSendSteer(
  state: ParkedSendSteerState,
): { cancelRun: boolean } | null {
  if (
    state.behavior !== "steer" ||
    !state.parkedBehindResponse ||
    state.otherHoldActive ||
    state.promptQueueActive ||
    state.researchActive
  ) {
    return null;
  }
  return { cancelRun: state.threadRunning };
}
