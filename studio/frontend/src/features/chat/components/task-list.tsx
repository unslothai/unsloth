// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ToolFallbackContent,
  ToolFallbackRoot,
  ToolFallbackTrigger,
} from "@/components/assistant-ui/tool-fallback";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { browserPanelAvailable, useBrowserStore } from "@/features/browser";
import { useT } from "@/i18n";
import {
  ChevronDownStandardIcon,
  ChevronUpStandardIcon,
} from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import {
  type ToolCallMessagePartComponent,
  useAuiState,
} from "@assistant-ui/react";
import {
  CheckListIcon,
  CheckmarkCircle02Icon,
  CircleIcon,
  SidebarRightIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useEffect, useMemo, useState } from "react";
import { create } from "zustand";
import { useChatActive } from "../runtime-provider";
import {
  type TaskItem,
  latestTaskList,
  parseTaskList,
  taskProgress,
} from "../lib/task-list";

const useTaskListStore = create<{ items: TaskItem[] | null }>(() => ({
  items: null,
}));

export function useTaskList(): TaskItem[] | null {
  return useTaskListStore((state) => state.items);
}

/** Publishes the chat's latest checklist for the composer strip and the side panel. */
export function TaskListBridge() {
  // A string, so a streamed token that leaves the list alone does not re-render.
  const serialized = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return JSON.stringify(latestTaskList(thread.messages, live));
  });
  // Compare keeps this runtime mounted behind it; its hidden chat's list must not show there.
  const shown = useChatActive();
  useEffect(() => {
    useTaskListStore.setState({
      items: shown ? (JSON.parse(serialized) as TaskItem[] | null) : null,
    });
  }, [serialized, shown]);
  useEffect(() => () => useTaskListStore.setState({ items: null }), []);
  return null;
}

function StepIcon({ status }: { status: TaskItem["status"] }) {
  if (status === "in_progress")
    return <Spinner className="size-3.5 shrink-0" />;
  return (
    <HugeiconsIcon
      icon={status === "completed" ? CheckmarkCircle02Icon : CircleIcon}
      strokeWidth={1.75}
      className={cn(
        "size-3.5 shrink-0",
        status === "completed" ? "text-primary" : "text-muted-foreground/70",
      )}
    />
  );
}

function TaskSteps({
  items,
  className,
}: { items: readonly TaskItem[]; className?: string }) {
  return (
    <ol className={cn("flex flex-col", className)}>
      {items.map((item, index) => (
        <li
          // biome-ignore lint/suspicious/noArrayIndexKey: the model resends the list; a step's place is its identity
          key={index}
          className={cn(
            "flex min-w-0 items-start gap-2.5 py-1.5 text-sm",
            item.status === "completed" &&
              "text-muted-foreground line-through decoration-muted-foreground/50",
            item.status === "in_progress" && "font-medium text-foreground",
          )}
        >
          <span className="flex h-5 items-center">
            <StepIcon status={item.status} />
          </span>
          <span dir="auto" className="min-w-0 flex-1 break-words">
            {item.step}
          </span>
        </li>
      ))}
    </ol>
  );
}

function OpenPlanButton() {
  const t = useT();
  if (!browserPanelAvailable()) return null;
  const label = t("browser.surfaces.openInPanel");
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={() =>
            useBrowserStore.getState().openSurface({ surface: "plan" })
          }
          className="grid size-7 shrink-0 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          <HugeiconsIcon
            icon={SidebarRightIcon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="top" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

/** Pinned above the composer while the checklist has steps left. */
export function TaskListStrip() {
  const t = useT();
  // From the thread this composer belongs to, not the main chat's published list: a side chat or a
  // compare pane shows its own checklist.
  const serialized = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return JSON.stringify(latestTaskList(thread.messages, live));
  });
  const items = useMemo(
    () => JSON.parse(serialized) as TaskItem[] | null,
    [serialized],
  );
  const [open, setOpen] = useState(false);
  const progress = useMemo(() => (items ? taskProgress(items) : null), [items]);
  if (!items || !progress || progress.finished) return null;
  const toggle = t(
    open ? "browser.surfaces.tasksHide" : "browser.surfaces.tasksShow",
  );
  return (
    <div
      data-task-list-strip=""
      className="relative z-0 mx-(--prompt-queue-margin,0.75rem) mb-[calc(-8px*var(--ui-space-scale,1))] overflow-hidden rounded-t-xl border border-border/60 bg-background pb-2 dark:bg-[color-mix(in_srgb,var(--card)_50%,var(--background))]"
    >
      <div className="flex min-h-9 items-center gap-2 ps-3 pe-1.5 pt-1">
        <HugeiconsIcon
          icon={CheckListIcon}
          strokeWidth={1.75}
          className="size-4 shrink-0 text-muted-foreground"
        />
        <button
          type="button"
          aria-expanded={open}
          aria-label={toggle}
          onClick={() => setOpen(!open)}
          className="flex min-w-0 flex-1 items-center gap-2 rounded-md text-start text-sm focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        >
          <span className="shrink-0 tabular-nums text-muted-foreground">
            {t("browser.surfaces.tasksProgress", {
              done: progress.done,
              total: progress.total,
            })}
          </span>
          {progress.current ? (
            <span dir="auto" className="min-w-0 truncate text-foreground">
              {progress.current.step}
            </span>
          ) : null}
          <HugeiconsIcon
            icon={open ? ChevronDownStandardIcon : ChevronUpStandardIcon}
            strokeWidth={2}
            className="ms-auto size-4 shrink-0 text-muted-foreground"
          />
        </button>
        <OpenPlanButton />
      </div>
      {open ? (
        <TaskSteps
          items={items}
          className="max-h-[28dvh] overflow-y-auto px-3"
        />
      ) : null}
    </div>
  );
}

export function TaskListPanel() {
  const t = useT();
  const items = useTaskList();
  if (!items) {
    return (
      <div
        className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground"
      >
        {t("browser.surfaces.planEmpty")}
      </div>
    );
  }
  const progress = taskProgress(items);
  return (
    <div className="size-full overflow-y-auto">
      <div className="flex flex-col gap-3 p-5">
        <div className="flex items-baseline gap-2">
          <h2 className="text-ui-15 font-medium text-foreground">
            {t("browser.surfaces.plan")}
          </h2>
          <span className="text-sm tabular-nums text-muted-foreground">
            {t("browser.surfaces.tasksProgress", {
              done: progress.done,
              total: progress.total,
            })}
          </span>
        </div>
        <div
          aria-hidden={true}
          className="h-1 overflow-hidden rounded-full bg-muted"
        >
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-300"
            style={{ width: `${(progress.done / progress.total) * 100}%` }}
          />
        </div>
        <TaskSteps items={items} />
      </div>
    </div>
  );
}

function TaskListGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} {...props} />;
}

/** The call in the transcript: progress in the label, the list it sent inside. */
export const TaskListToolUI: ToolCallMessagePartComponent<{
  todos?: unknown;
}> = ({ args, status }) => {
  const t = useT();
  const items = parseTaskList(args);
  const progress = items ? taskProgress(items) : null;
  return (
    <ToolFallbackRoot>
      <ToolFallbackTrigger
        toolName={t("browser.surfaces.plan")}
        status={status}
        icon={status?.type === "complete" ? TaskListGlyph : undefined}
        suffix={
          progress
            ? t("browser.surfaces.tasksProgress", {
                done: progress.done,
                total: progress.total,
              })
            : undefined
        }
      />
      <ToolFallbackContent>
        {items ? <TaskSteps items={items} /> : null}
      </ToolFallbackContent>
    </ToolFallbackRoot>
  );
};
