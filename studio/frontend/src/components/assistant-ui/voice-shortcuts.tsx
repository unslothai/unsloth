// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useChatActive } from "@/features/chat";
import { useShortcut, useVoiceSettingsStore } from "@/features/settings";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { useAui } from "@assistant-ui/react";
import type { FC } from "react";

/** Read-aloud chords for the visible chat; a second press while it reads stops it, like the reply's own button. */
export const VoiceShortcuts: FC = () => {
  const aui = useAui();
  const t = useT();
  // False for the single chat kept mounted behind Compare or off-route.
  const active = useChatActive();

  useShortcut(
    "readLastReplyAloud",
    () => {
      const thread = aui.thread();
      const state = thread.getState();
      if (state.speech) {
        try {
          thread.stopSpeaking();
        } catch {
          // Already ended.
        }
        return;
      }
      if (!useVoiceSettingsStore.getState().ttsEnabled) return;
      const last = [...state.messages]
        .reverse()
        .find((message) => message.role === "assistant" && message.status?.type === "complete");
      if (!last) {
        toast(t("messageActions.nothingToRead"));
        return;
      }
      try {
        thread.message({ id: last.id }).speak();
      } catch {
        // No speech adapter, or the message is gone.
      }
    },
    { enabled: active },
  );

  useShortcut(
    "toggleAutoReadAloud",
    () => {
      const { autoReadAloud, setAutoReadAloud } = useVoiceSettingsStore.getState();
      setAutoReadAloud(!autoReadAloud);
      toast(t(autoReadAloud ? "messageActions.autoReadOff" : "messageActions.autoReadOn"));
    },
    { enabled: active },
  );

  return null;
};
