// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAuiState } from "@assistant-ui/react";
import { useEffect } from "react";
import { useClawStore } from "./store";

/** Mounted on Chat's surface: keeps the saved id of the chat on screen, so returning from the
 * Claw window reopens it even when it was a new chat that had no saved id in the URL. */
export function ChatThreadMemory(): null {
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? null);
  useEffect(() => {
    useClawStore.setState({ chatThreadId: remoteId });
  }, [remoteId]);
  return null;
}
