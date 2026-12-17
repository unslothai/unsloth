// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate, useRouterState } from "@tanstack/react-router";
import { useCallback, useMemo } from "react";
import { type ClawTab, validateClawSearch } from "../claw-search";
import { type ClawSettingsSection, useClawStore } from "../store";

/** The Claw window's open tab and conversation, from /claw's search (these render only there). */
export function useClawView(): {
  pane: ClawTab;
  conversation: string | null;
  setPane: (pane: ClawTab) => void;
  /** The Settings tab, scrolled to one section, which it highlights briefly. */
  openSettings: (section: ClawSettingsSection) => void;
  openConversation: (threadId: string | null, pane?: ClawTab) => void;
} {
  const navigate = useNavigate();
  const raw = useRouterState({ select: (state) => state.location.search }) as Record<
    string,
    unknown
  >;
  const search = useMemo(() => validateClawSearch(raw ?? {}), [raw]);
  const pane = search.pane ?? "chat";
  const conversation = search.conversation ?? null;
  const setPane = useCallback(
    (next: ClawTab) => {
      void navigate({
        to: "/claw",
        search: {
          ...(conversation ? { conversation } : {}),
          ...(next !== "chat" ? { pane: next } : {}),
        },
      });
    },
    [conversation, navigate],
  );
  const openSettings = useCallback(
    (section: ClawSettingsSection) => {
      useClawStore.setState({ settingsSection: section });
      setPane("settings");
    },
    [setPane],
  );
  const openConversation = useCallback(
    (threadId: string | null, next: ClawTab = "chat") => {
      void navigate({
        to: "/claw",
        search: {
          ...(threadId ? { conversation: threadId } : {}),
          ...(next !== "chat" ? { pane: next } : {}),
        },
      });
    },
    [navigate],
  );
  return { pane, conversation, setPane, openSettings, openConversation };
}
