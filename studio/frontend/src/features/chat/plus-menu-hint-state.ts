// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Per account, like the model picker card: armed by onboarding, "done" once the user has seen it through.
export const PLUS_MENU_HINT_PREFIX = "unsloth_plus_menu_hint:";

export type PlusMenuHintState = "pending" | "done" | null;

export function readPlusMenuHint(
  storage: Pick<Storage, "getItem">,
  key: string,
): PlusMenuHintState {
  try {
    const value = storage.getItem(key);
    return value === "pending" || value === "done" ? value : null;
  } catch {
    return "done";
  }
}

export interface PlusMenuHintStore {
  read: () => PlusMenuHintState;
  write: (value: "pending" | "done") => void;
}

/**
 * Show-once. The first time the hint is drawn, storage flips to "done", so a reload, another tab or a
 * later visit never brings it back; an in-tab latch keeps that one showing until it is dismissed or
 * hidden for any reason (picker opened, page left), after which it is gone for good.
 */
export function createPlusMenuHintLifecycle(store: PlusMenuHintStore) {
  let live = false;
  return {
    state(): PlusMenuHintState {
      return live ? "pending" : store.read();
    },
    /** Onboarding arms it once; never again after it has been shown. */
    arm(): void {
      if (store.read() === null) store.write("pending");
    },
    shown(): void {
      if (store.read() !== "pending") return;
      live = true;
      store.write("done");
    },
    finish(): void {
      live = false;
      if (store.read() === "pending") store.write("done");
    },
    /** Another account's storage: this tab's latch is not theirs. */
    reset(): void {
      live = false;
    },
  };
}

export interface PlusMenuHintGate {
  state: PlusMenuHintState;
  modelReady: boolean;
  pickerOpen: boolean;
  plusOpen: boolean;
  onboarding: boolean;
  chatActive: boolean;
  messageCount: number;
}

// Never stacked on the picker or the menu: it comes after the model is picked and the picker has closed.
export function plusMenuHintVisible(gate: PlusMenuHintGate): boolean {
  return (
    gate.state === "pending" &&
    gate.modelReady &&
    !gate.pickerOpen &&
    !gate.plusOpen &&
    !gate.onboarding &&
    gate.chatActive &&
    gate.messageCount === 0
  );
}
