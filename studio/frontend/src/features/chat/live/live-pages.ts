// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readLivePages, saveLivePage } from "../api/live-pages-api";
import { hashArtifactCode } from "../artifacts/types";
import { isThreadIncognito } from "../utils/chat-history-storage";
import { markFrozenChat } from "./frozen-chat";
import { liveSource } from "./live-fences";
import { type LivePagesStore, createLivePagesStore } from "./live-pages-store";

/** The saved rows of this window. */
export const livePages: LivePagesStore = createLivePagesStore({
  prepare: () => markFrozenChat(livePages.hold),
  read: readLivePages,
  save: saveLivePage,
  isLocal: isThreadIncognito,
  setTimeout: (run, ms) => window.setTimeout(run, ms),
  clearTimeout: (timer) => window.clearTimeout(timer),
});

/** Tells the pages of one reply apart. */
export function pageHash(source: string): string {
  return hashArtifactCode(liveSource(source));
}
