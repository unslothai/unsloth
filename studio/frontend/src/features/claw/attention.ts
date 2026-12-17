// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { openApprovals } from "./events";
import { useClawStore } from "./store";

/** What the sidebar's Claw row shows: approvals waiting, and job reports written to the
 * conversation since the owner last had the Claw window open. */
export function useClawAttention(onClaw: boolean): { notice: boolean; approvals: number } {
  const approvals = useClawStore((state) => openApprovals(state.status).length);
  const unseen = useClawStore((state) => state.unseen);
  useEffect(() => {
    if (onClaw && unseen > 0) useClawStore.getState().clearUnseen();
  }, [onClaw, unseen]);
  return { notice: approvals > 0 || (!onClaw && unseen > 0), approvals };
}
