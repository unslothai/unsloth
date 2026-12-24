// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useT } from "@/i18n";
import { StopIcon } from "@/lib/media-control-icons";
import { cn } from "@/lib/utils";
import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";
import { toast } from "sonner";
import { useClawView } from "../chat/use-claw-view";
import { useClawStore } from "../store";
import type { ClawRun } from "../types";

export const MENU = "pill-menu menu-soft-surface border-0 ring-0";

export function useJobActions(reload: () => void) {
  const t = useT();
  const { openConversation } = useClawView();
  return {
    act: (action: () => Promise<unknown>) => {
      void action().then(reload, (error: unknown) =>
        toast.error(t("claw.jobs.actionFailed"), {
          description: error instanceof Error ? error.message : String(error),
        }),
      );
    },
    openRun: (threadId: string, name: string) => {
      useClawStore.setState((state) => ({
        runThreads: { ...state.runThreads, [threadId]: name },
      }));
      openConversation(threadId);
    },
  };
}

/** Its own model loads once nobody uses the current one. */
export const runWaits = (run: ClawRun | null): boolean =>
  run?.error_code === "model_waiting" && Boolean(run?.retry_at);

export const runFailed = (run: ClawRun | null): run is ClawRun =>
  run?.status === "failed" || (Boolean(run?.retry_at) && !runWaits(run));

export function JobItem({
  icon,
  title,
  status,
  failed = false,
  failure,
  dimmed = false,
  onOpen,
  menu,
  action,
}: {
  icon: ReactNode;
  title: string;
  status: ReactNode;
  failed?: boolean;
  failure?: string;
  dimmed?: boolean;
  onOpen: () => void;
  menu: ReactNode;
  action: ReactNode;
}): ReactElement {
  const t = useT();
  const more = t("scheduledTasks.options");
  return (
    <div className="flex items-center gap-1 py-1">
      <button
        type="button"
        onClick={onOpen}
        data-claw-job-open=""
        className="-ml-2.5 flex min-w-0 flex-1 cursor-pointer items-center gap-3 rounded-xl px-2.5 py-2 text-left transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-muted/70"
      >
        <span
          className={cn(
            "flex size-9 shrink-0 items-center justify-center rounded-full bg-background",
            dimmed && "opacity-60 grayscale",
          )}
        >
          {icon}
        </span>
        <span className="flex min-w-0 flex-1 flex-col gap-0.5">
          <span
            className={cn(
              "truncate text-sm font-medium",
              dimmed ? "text-muted-foreground" : "text-foreground",
            )}
          >
            {title}
          </span>
          <span
            className={cn(
              "truncate text-xs first-letter:uppercase",
              failed ? "text-destructive" : "text-muted-foreground",
            )}
            title={failed ? failure : undefined}
            data-claw-problem={failed ? "" : undefined}
          >
            {status}
          </span>
        </span>
      </button>
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            aria-label={`${title}: ${more}`}
            title={more}
            className="flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring aria-expanded:bg-muted aria-expanded:text-foreground"
          >
            <HugeiconsIcon
              icon={MoreHorizontalIcon}
              strokeWidth={2}
              className="size-4"
            />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className={cn(MENU, "w-44")}>
          {menu}
        </DropdownMenuContent>
      </DropdownMenu>
      <span className="ml-1.5 flex w-[calc(34px*var(--ui-space-scale,1))] shrink-0 justify-end">
        {action}
      </span>
    </div>
  );
}

export function MenuRow({
  icon,
  label,
  onSelect,
  danger = false,
}: {
  icon: IconSvgElement;
  label: string;
  onSelect: () => void;
  danger?: boolean;
}): ReactElement {
  return (
    <DropdownMenuItem
      onSelect={onSelect}
      variant={danger ? "destructive" : "default"}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
      {label}
    </DropdownMenuItem>
  );
}

export function StopRunRow({
  run,
  onSelect,
}: { run: ClawRun | null; onSelect: () => void }): ReactElement | null {
  const t = useT();
  if (run?.status !== "running" && run?.status !== "queued") return null;
  return (
    <MenuRow icon={StopIcon} label={t("claw.jobs.stop")} onSelect={onSelect} />
  );
}

export function FailedRun({
  reason,
  onRetry,
}: { reason: string; onRetry: () => void }): ReactElement {
  const t = useT();
  return (
    <div
      className="flex items-center gap-3 rounded-[20px] bg-destructive/10 py-2.5 pr-3 pl-5"
      data-claw-failed-run=""
    >
      <p className="line-clamp-3 min-w-0 flex-1 text-ui-13 text-destructive" title={reason}>
        {reason}
      </p>
      <Button type="button" size="sm" variant="outline" onClick={onRetry}>
        {t("claw.cards.retry")}
      </Button>
    </div>
  );
}

export function MinutesSelect({
  value,
  choices,
  label,
  format,
  onChange,
  className,
}: {
  value: number;
  choices: readonly number[];
  label: string;
  format: (minutes: number) => string;
  onChange: (minutes: number) => void;
  className?: string;
}): ReactElement {
  return (
    <Select
      value={String(value)}
      onValueChange={(next) => onChange(Number(next))}
    >
      <SelectTrigger className={className} aria-label={label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end" className="pill-menu">
        {[...new Set([...choices, value])]
          .sort((a, b) => a - b)
          .map((minutes) => (
            <SelectItem key={minutes} value={String(minutes)}>
              {format(minutes)}
            </SelectItem>
          ))}
      </SelectContent>
    </Select>
  );
}
