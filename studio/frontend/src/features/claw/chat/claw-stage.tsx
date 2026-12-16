// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, type ReactNode, useMemo } from "react";
import { ClawThreadContext, type ClawThread } from "../claw-thread-context";
import { useClawStore } from "../store";

/** The Claw window around Studio's Thread: it tells the chat components they show a claw thread. */
export function ClawStage({
  threadId,
  children,
}: {
  threadId?: string;
  children: ReactNode;
}): ReactElement {
  const status = useClawStore((state) => state.status);
  const value = useMemo<ClawThread | null>(() => {
    if (!threadId) return null;
    const current = threadId === status?.thread_id;
    return {
      threadId,
      current,
      readOnly: !current,
      name: status?.name ?? "Claw",
      running: Boolean(status?.running),
    };
  }, [threadId, status?.thread_id, status?.name, status?.running]);
  if (!value) {
    return <div data-claw-empty="" className="flex flex-1 items-center justify-center" />;
  }
  return <ClawThreadContext.Provider value={value}>{children}</ClawThreadContext.Provider>;
}
