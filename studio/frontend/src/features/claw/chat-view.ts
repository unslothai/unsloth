// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";
import { saveClawChatView } from "./api";
import { useClawStore } from "./store";
import type { ClawChatView } from "./types";

export function chooseChatView(view: ClawChatView): void {
  const before = useClawStore.getState().status?.chat_view;
  const show = (chat_view: ClawChatView | undefined) =>
    useClawStore.setState((store) => (store.status ? { status: { ...store.status, chat_view } } : {}));
  show(view);
  void saveClawChatView(view).catch(() => {
    show(before);
    toast.error(translate("claw.settings.saveFailed"));
  });
}
