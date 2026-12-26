// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { saveClawChatView, saveClawExpandThinking } from "./api";
import { useClawStore } from "./store";
import type { ClawChatView, ClawStatus } from "./types";

function choose<K extends "chat_view" | "expand_thinking">(
  key: K,
  value: ClawStatus[K],
  save: () => Promise<unknown>,
): void {
  const before = useClawStore.getState().status?.[key];
  const show = (next: ClawStatus[K] | undefined) =>
    useClawStore.setState((store) => (store.status ? { status: { ...store.status, [key]: next } } : {}));
  show(value);
  void save().catch(() => {
    show(before);
    toast.error(translate("claw.settings.saveFailed"));
  });
}

export const chooseChatView = (view: ClawChatView): void => choose("chat_view", view, () => saveClawChatView(view));

export const chooseExpandThinking = (on: boolean): void =>
  choose("expand_thinking", on, () => saveClawExpandThinking(on));
