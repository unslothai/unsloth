// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ChatsSection, validateChatsSection } from "./chats/model";
import { LIBRARY_URL_SORTS, type LibraryUrlSort } from "./settings-store";

export const LIBRARY_TABS = [
  "suggested",
  "favorites",
  "folders",
  // Chats show only here and, when starred, in Favorites.
  "chats",
  "agent",
  "images",
  "videos",
  "audio",
  "models",
  "all",
] as const;
export type LibraryTab = (typeof LIBRARY_TABS)[number];

export interface LibrarySearch {
  show?: LibraryTab;
  folder?: string;
  item?: string;
  sort?: LibraryUrlSort;
  filter?: "files";
  chatView?: ChatsSection;
  chatSection?: string;
}

export function validateLibrarySearch(search: Record<string, unknown>): LibrarySearch {
  const show = LIBRARY_TABS.find((entry) => entry === search.show);
  return {
    ...(show ? { show } : {}),
    ...(typeof search.folder === "string" ? { folder: search.folder } : {}),
    ...(typeof search.item === "string" ? { item: search.item } : {}),
    ...(LIBRARY_URL_SORTS.includes(search.sort as LibraryUrlSort)
      ? { sort: search.sort as LibraryUrlSort }
      : {}),
    ...(search.filter === "files" ? { filter: "files" as const } : {}),
    ...(validateChatsSection(search.chatView) ? { chatView: validateChatsSection(search.chatView) } : {}),
    ...(typeof search.chatSection === "string" ? { chatSection: search.chatSection } : {}),
  };
}
