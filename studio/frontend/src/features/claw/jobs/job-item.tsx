// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ReactElement, ReactNode } from "react";
import { toast } from "sonner";
import { useClawView } from "../chat/use-claw-view";
import { useClawStore } from "../store";

export const ROW_BUTTON =
  "flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition hover:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 data-[state=open]:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]";
export const BARE_SELECT =
  "h-8 w-auto gap-1 border-transparent bg-transparent px-2 text-ui-13 text-muted-foreground tabular-nums shadow-none hover:text-foreground focus-visible:ring-1 dark:bg-transparent";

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

/** Heartbeat and jobs share this: an icon, a name, one line of status, and settings behind a click. */
export function JobItem({
  icon,
  title,
  status,
  problem,
  problemTitle,
  dimmed = false,
  filled = false,
  open,
  onToggle,
  actions,
  children,
}: {
  icon: ReactNode;
  title: string;
  status: ReactNode;
  problem?: string | null;
  problemTitle?: string;
  dimmed?: boolean;
  filled?: boolean;
  open: boolean;
  onToggle: () => void;
  actions: ReactNode;
  children: ReactNode;
}): ReactElement {
  return (
    <div
      className={cn(
        "rounded-2xl transition-colors",
        open || filled
          ? "bg-muted/50 dark:bg-muted/40"
          : "hover:bg-muted/50 dark:hover:bg-muted/40",
      )}
    >
      <div className="flex items-center gap-3 px-3 py-3">
        <span
          className={cn(
            "flex size-10 shrink-0 items-center justify-center rounded-xl",
            open || filled ? "bg-background" : "bg-muted",
            dimmed && "opacity-50 grayscale",
          )}
        >
          {icon}
        </span>
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={open}
          className="flex min-w-0 flex-1 cursor-pointer flex-col gap-0.5 rounded-md text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          <span className="flex max-w-full items-center gap-1">
            <span
              className={cn(
                "truncate text-ui-14 font-medium text-foreground",
                dimmed && "text-muted-foreground",
              )}
            >
              {title}
            </span>
            <HugeiconsIcon
              icon={ArrowDown01Icon}
              strokeWidth={1.75}
              className={cn(
                "size-3.5 shrink-0 text-muted-foreground transition-transform motion-reduce:transition-none",
                !open && "-rotate-90",
              )}
            />
          </span>
          <span className="block max-w-full text-ui-13 text-muted-foreground first-letter:uppercase">
            {status}
          </span>
          {problem ? (
            <span
              className="line-clamp-2 text-ui-13 text-destructive"
              title={problemTitle}
              data-claw-problem=""
            >
              {problem}
            </span>
          ) : null}
        </button>
        <span className="flex shrink-0 items-center gap-1">{actions}</span>
      </div>
      {open ? (
        <div className="flex flex-col divide-y divide-border/60 border-t border-border/60 px-4 pb-2">
          {children}
        </div>
      ) : null}
    </div>
  );
}

export function Setting({
  label,
  hint,
  children,
}: { label: string; hint?: string; children: ReactNode }): ReactElement {
  return (
    <div
      className="flex min-h-11 flex-wrap items-center justify-between gap-x-3 py-1 text-ui-13"
      title={hint}
    >
      <span className="text-foreground">{label}</span>
      <span className="-mr-2 ml-auto flex items-center">{children}</span>
    </div>
  );
}

export function MinutesSelect({
  value,
  choices,
  label,
  format,
  onChange,
}: {
  value: number;
  choices: readonly number[];
  label: string;
  format: (minutes: number) => string;
  onChange: (minutes: number) => void;
}): ReactElement {
  return (
    <Select
      value={String(value)}
      onValueChange={(next) => onChange(Number(next))}
    >
      <SelectTrigger className={BARE_SELECT} aria-label={label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end">
        {/* A value set from chat or Telegram may not be one of the choices. */}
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
