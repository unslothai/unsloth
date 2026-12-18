// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useAuiState } from "@assistant-ui/react";
import { useEffect } from "react";
import { useClawStore } from "./store";

export function ChatThreadMemory(): null {
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId ?? null);
  useEffect(() => {
    useClawStore.setState({ chatThreadId: remoteId });
  }, [remoteId]);
  return null;
}
