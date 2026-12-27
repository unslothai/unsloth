// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";

export const NativeAttachmentDragContext = createContext(false);

export const NativeAttachmentTargetContext = createContext<{
  key: string;
  threadId: string | null;
} | null>(null);

export function useNativeAttachmentTargetKey(runtimeId?: string, remoteId?: string): string | null {
  const target = useContext(NativeAttachmentTargetContext);
  if (!target) return null;
  // Navigation can commit before assistant-ui switches the composer.
  if (runtimeId !== undefined && target.threadId !== runtimeId && target.threadId !== (remoteId ?? null)) {
    return null;
  }
  return target.key;
}
