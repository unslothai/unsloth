// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { toast } from "@/lib/toast";

// The assistant preferences store's persisted key, read directly so the shell need not load the
// characters feature until New chat actually opens an assistant.
const ASSISTANT_PREFERENCES_KEY = "unsloth_assistant_preferences";

function defaultAssistantId(): string | null {
  try {
    const raw = window.localStorage.getItem(ASSISTANT_PREFERENCES_KEY);
    const id = raw ? (JSON.parse(raw) as { state?: { defaultAssistantId?: unknown } }).state?.defaultAssistantId : null;
    return typeof id === "string" && id ? id : null;
  } catch {
    return null;
  }
}

/** Starts New chat as the default assistant, if one is set; false leaves the caller's plain chat to it. */
export function newChatAsDefaultAssistant(openThread: (threadId: string) => void, plain: () => void): boolean {
  const id = defaultAssistantId();
  if (!id) return false;
  void import("@/features/characters/actions")
    .then((m) => m.startCharacterChat([id]))
    .then(openThread, (error: unknown) => {
      toast.error(translate("settings.assistants.defaultFailed"), {
        description: error instanceof Error ? error.message : String(error),
      });
      plain();
    });
  return true;
}
