// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo } from "react";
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

/** The claw's threads Studio knows of now: its conversation, its live turn, its running jobs and
 * the job runs the window opened. They have the Claw row, so Chat's sidebar leaves them out. */
function useClawThreadKey(): string {
  return useClawStore((state) => {
    const ids = new Set<string>(Object.keys(state.runThreads));
    const status = state.status;
    if (status?.thread_id) ids.add(status.thread_id);
    if (status?.turn.thread_id) ids.add(status.turn.thread_id);
    for (const job of status?.jobs_running ?? []) if (job.thread_id) ids.add(job.thread_id);
    for (const approval of status?.approvals ?? []) if (approval.thread_id) ids.add(approval.thread_id);
    return [...ids].sort().join("\n");
  });
}

/** Chat's running threads, less the claw's (a claw turn is not a chat to return to). */
export function useRunningOutsideClaw(
  running: Record<string, boolean>,
): Record<string, boolean> {
  const key = useClawThreadKey();
  return useMemo(() => {
    if (!key) return running;
    const claw = new Set(key.split("\n"));
    if (!Object.keys(running).some((id) => claw.has(id))) return running;
    return Object.fromEntries(Object.entries(running).filter(([id]) => !claw.has(id)));
  }, [running, key]);
}

/** Threads waiting for an approval, less the claw's (its row and tray show those). */
export function useWaitingOutsideClaw(waiting: ReadonlySet<string>): ReadonlySet<string> {
  const key = useClawThreadKey();
  return useMemo(() => {
    if (!key) return waiting;
    const claw = new Set(key.split("\n"));
    if (![...waiting].some((id) => claw.has(id))) return waiting;
    return new Set([...waiting].filter((id) => !claw.has(id)));
  }, [waiting, key]);
}
