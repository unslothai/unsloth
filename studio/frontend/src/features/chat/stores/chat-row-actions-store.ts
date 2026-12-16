// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { SidebarItem } from "../hooks/use-chat-sidebar-items";

export interface ChatRowActions {
  pinned: boolean;
  unread: boolean;
  rename: () => void;
  togglePin: () => void;
  toggleUnread: () => void;
  archive: () => void;
  remove: () => void;
}

/** Published by the sidebar, which owns the rename and delete dialogs; null while it is unmounted. */
export const useChatRowActionsStore = create<{
  actionsFor: ((item: SidebarItem) => ChatRowActions) | null;
}>(() => ({ actionsFor: null }));
