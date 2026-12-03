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
