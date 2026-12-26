// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useNavigate, useRouterState } from "@tanstack/react-router";
import { useCallback, useMemo } from "react";
import { type ClawTab, validateClawSearch } from "../claw-search";
import { type ClawSettingsSection, useClawStore } from "../store";
import { uncoverPanel } from "./panel-room";

export function useClawView(): {
  pane: ClawTab;
  conversation: string | null;
  setPane: (pane: ClawTab) => void;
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
      if (next !== "chat") uncoverPanel();
      void navigate({
        to: "/agent",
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
        to: "/agent",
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
