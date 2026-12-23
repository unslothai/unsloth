// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useCallback, useEffect, useMemo, useState } from "react";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { clawJobAction, getClawJobs, markClawConversation, patchClawSettings } from "../api";
import { jobTitle } from "../jobs/job-name";
import { onClawEffect, useClawStore } from "../store";
import type { ClawConversation, ClawJob, ClawJobs } from "../types";
import { HEARTBEAT, type LiveThreads, chatKey } from "./activity-tasks";
import { useClawView } from "./use-claw-view";

export function useJobs(): { jobs: ClawJobs | null; settled: boolean; reload: () => void } {
  const running = useClawStore((state) => state.status?.jobs_running.length ?? 0);
  const [jobs, setJobs] = useState<ClawJobs | null>(null);
  const [settled, setSettled] = useState(false);
  const reload = useCallback(() => {
    void getClawJobs()
      .then(setJobs, () => undefined)
      .then(() => setSettled(true));
  }, []);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a job starting or ending is the refetch trigger.
  useEffect(() => reload(), [running, reload]);
  useEffect(
    () =>
      onClawEffect((effect) => {
        if (effect.kind === "jobsChanged" || effect.kind === "turnFinished" || effect.kind === "settingsChanged") reload();
      }),
    [reload],
  );
  return { jobs, settled, reload };
}

export function useLiveThreads(): LiveThreads {
  const turn = useClawStore((state) => state.status?.turn);
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const approvals = useClawStore((state) => state.status?.approvals);
  return useMemo(() => {
    const working = turn?.active ? (turn.thread_id ?? current) : null;
    const open = (approvals ?? []).filter((approval) => approval.outcome === null);
    return {
      working: new Set(working ? [working] : []),
      waiting: new Set(open.map((approval) => approval.thread_id)),
    };
  }, [turn, current, approvals]);
}

/** The task whose page the Activity tab shows; a conversation's only while it is on screen. */
export function useShownTask(): string | null {
  const task = useClawStore((state) => state.task);
  const current = useClawStore((state) => state.status?.thread_id ?? null);
  const { pane, conversation } = useClawView();
  if (pane !== "chat" || !task) return null;
  return task.startsWith("chat:") && task !== chatKey(conversation ?? current ?? "") ? null : task;
}

export const showTask = (task: string | null): void => useClawStore.setState({ task });

export function useJobName(): (job: Pick<ClawJob, "slug">) => string {
  const t = useT();
  return ({ slug }) => (slug === HEARTBEAT ? t("claw.jobs.heartbeat") : jobTitle(slug));
}

export const canReopen = (job: ClawJob): boolean => !job.finished;

export function useCompleteTask(reload: () => void) {
  const t = useT();
  const nameOf = useJobName();
  const save = (action: Promise<unknown>, then?: () => void) =>
    void action.then(
      () => {
        reload();
        then?.();
      },
      (error: unknown) =>
        toast.error(t("claw.jobs.actionFailed"), {
          description: error instanceof Error ? error.message : String(error),
        }),
    );
  const setJob = ({ slug }: ClawJob, done: boolean) =>
    slug === HEARTBEAT
      ? patchClawSettings({ heartbeat: { enabled: !done } })
      : clawJobAction(slug, done ? "complete" : "resume");
  return {
    completeJob: (job: ClawJob, done: boolean) =>
      save(setJob(job, done), () => {
        if (!done) return;
        toast(t("claw.task.stopped", { name: nameOf(job) }), {
          action: { label: t("shell.sections.undo"), onClick: () => save(setJob(job, false)) },
        });
      }),
    completeChat: (chat: ClawConversation, done: boolean) => save(markClawConversation(chat.thread_id, done)),
  };
}
