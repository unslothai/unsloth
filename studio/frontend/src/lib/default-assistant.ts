// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { translate } from "@/i18n";
import { createNavigationNonce } from "@/lib/navigation-nonce";
import { toast } from "@/lib/toast";
import type { RouterHistory } from "@tanstack/react-router";

// Avoids loading the characters feature.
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

function onceFreeToLeave(history: RouterHistory, go: () => void): void {
  const leave = createNavigationNonce();
  const stop = history.subscribe(({ location }) => {
    stop();
    if ((location.state as { leave?: string }).leave === leave) go();
  });
  history.replace(history.location.href, { ...history.location.state, leave } as typeof history.location.state);
}

/** Callbacks must pass `ignoreBlocker`. */
export function newChatAsDefaultAssistant(
  history: RouterHistory,
  openThread: (threadId: string) => void,
  plain: () => void,
): boolean {
  const id = defaultAssistantId();
  if (!id) return false;
  onceFreeToLeave(history, () => {
    void import("@/features/characters/actions")
      .then((m) => m.startCharacterChat([id]))
      .then(openThread, (error: unknown) => {
        toast.error(translate("settings.assistants.defaultFailed"), {
          description: error instanceof Error ? error.message : String(error),
        });
        plain();
      });
  });
  return true;
}
