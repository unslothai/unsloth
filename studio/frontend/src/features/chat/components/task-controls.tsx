// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { translate, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { visibleInterval } from "@/lib/visible-interval";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useEffect, useState } from "react";
import { create } from "zustand";
import {
  type BackgroundTask,
  HIDDEN_POLL_MS,
  RUNNING_POLL_MS,
  listBackgroundTasks,
} from "../background-tasks";
import { formatElapsed } from "../lib/activity";
import { CHAT_FILE_ICON_BUTTON } from "./chat-file-icon";

/** `since` is this computer's time, in ms: Studio can run on one whose clock differs. */
export type ChatTask = BackgroundTask & { since: number };

const NO_TASKS: ChatTask[] = [];
const useTasksStore = create<{
  threadId: string | null;
  tasks: ChatTask[];
  asked: number;
}>(() => ({
  threadId: null,
  tasks: NO_TASKS,
  asked: 0,
}));

export const useChatTasks = () => useTasksStore((state) => state.tasks);
export const useChatTasksThread = () =>
  useTasksStore((state) => state.threadId);
export const rereadChatTasks = () =>
  useTasksStore.setState((state) => ({ asked: state.asked + 1 }));

/** A task that only ran on stays the same object, so its row is not drawn again. */
function kept(last: ChatTask[], found: BackgroundTask[]): ChatTask[] {
  const next = found.map((task) => {
    const before = last.find(({ id }) => id === task.id);
    return before?.state === task.state
      ? before
      : { ...task, since: Date.now() - task.elapsedS * 1000 };
  });
  const same = next.length === last.length && next.every((task, at) => task === last[at]);
  return same ? last : next;
}

/** `labels` names the tasks the chat's calls became, so a new one is read at once. */
export function useChatTasksPoll(threadId: string | null, labels: string) {
  const asked = useTasksStore((state) => state.asked);
  useEffect(
    () => useTasksStore.setState({ threadId, tasks: NO_TASKS }),
    [threadId],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: labels and asked only read again
  useEffect(() => {
    if (!threadId) return;
    let timer: number | undefined;
    let left = false;
    const read = async () => {
      const found = await listBackgroundTasks(threadId).catch(() => null);
      if (left) return;
      if (found)
        useTasksStore.setState(({ tasks }) => ({ tasks: kept(tasks, found) }));
      const { tasks } = useTasksStore.getState();
      if (tasks.some((task) => task.state === "running"))
        timer = window.setTimeout(
          () => void read(),
          document.hidden ? HIDDEN_POLL_MS : RUNNING_POLL_MS,
        );
    };
    void read();
    return () => {
      left = true;
      window.clearTimeout(timer);
    };
  }, [threadId, labels, asked]);
}

export function TaskTime({
  since,
  took,
  className,
}: { since?: number; took?: number; className?: string }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (since === undefined) return;
    const tick = () => setNow(Date.now());
    tick();
    return visibleInterval(tick, 1000);
  }, [since]);
  const seconds = since === undefined ? took : (now - since) / 1000;
  if (seconds === undefined || seconds < 1) return null;
  return (
    <span
      className={cn("shrink-0 tabular-nums text-muted-foreground", className)}
    >
      {formatElapsed(seconds)}
    </span>
  );
}

export type Stoppable = { id: string; stop?: () => Promise<unknown> };

const useStopping = create<Record<string, boolean>>(() => ({}));
const setStopping = (id: string, stopping: boolean) =>
  useStopping.setState({ [id]: stopping });

export async function stopTask({ id, stop }: Stoppable): Promise<void> {
  if (!stop || useStopping.getState()[id]) return;
  setStopping(id, true);
  try {
    await stop();
  } catch (error) {
    setStopping(id, false);
    toast.error(translate("browser.surfaces.stopFailed"), {
      description: error instanceof Error ? error.message : undefined,
    });
  }
}

/** Keeps its spinner until the task has ended, when its row leaves the running list. */
export function StopTask({ item, name }: { item: Stoppable; name: string }) {
  const t = useT();
  const { id } = item;
  const stopping = useStopping((state) => state[id] ?? false);
  useEffect(() => () => setStopping(id, false), [id]);
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          data-stop-task=""
          aria-label={`${t("browser.surfaces.stopTask")}: ${name}`}
          aria-disabled={stopping}
          onClick={() => void stopTask(item)}
          className={cn(CHAT_FILE_ICON_BUTTON, "text-foreground")}
        >
          {stopping ? (
            <Spinner className="size-3.5" />
          ) : (
            <span aria-hidden="true" className="size-2.5 rounded-[3px] bg-current" />
          )}
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {t("browser.surfaces.stopTask")}
      </TooltipContent>
    </Tooltip>
  );
}
