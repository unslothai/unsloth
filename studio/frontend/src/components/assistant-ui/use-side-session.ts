// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useInComparePane, useInDetachedChat } from "@/features/chat";
import { useAuiState } from "@assistant-ui/react";
import { sideSession } from "./sandbox-files";

export function useSideSession<T extends string | undefined>(sessionId: T): T | string {
  const inPane = useInComparePane();
  const detached = useInDetachedChat();
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  return sessionId && threadId && inPane && !detached ? sideSession(sessionId, threadId) : sessionId;
}
