// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useBrowserStore } from "@/features/browser";
import { useMemo } from "react";
import { sideChatFileSessions } from "../lib/side-chat";
import { useSideChatHistory } from "./side-chat-history";

export function useSideChatFileSessions(): string[] {
  const chat = useBrowserStore((state) => state.chat);
  const sessions = useSideChatHistory((state) => state.sessions);
  return useMemo(
    () =>
      sessions
        .filter((session) => session.chat === chat)
        .flatMap(
          ({ fileSessions, repo }) => fileSessions ?? sideChatFileSessions(repo),
        ),
    [chat, sessions],
  );
}
