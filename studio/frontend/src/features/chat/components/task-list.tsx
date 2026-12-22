// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ToolFallbackContent,
  ToolFallbackRoot,
  ToolFallbackTrigger,
} from "@/components/assistant-ui/tool-fallback";
import { Spinner } from "@/components/ui/spinner";
import { SurfaceHeader } from "@/features/browser/surface-tab";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { Tick02Icon } from "@/lib/tick-icon";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  type ToolCallMessagePartComponent,
  useAuiState,
} from "@assistant-ui/react";
import {
  CheckListIcon,
  CheckmarkCircle02Icon,
  CircleIcon,
  Copy01Icon,
  Download01Icon,
  PauseCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useEffect, useRef, useState } from "react";
import { create } from "zustand";
import { useChatActive } from "../runtime-provider";
import {
  type TaskItem,
  latestTaskList,
  parseTaskList,
  taskListMarkdown,
  taskProgress,
} from "../lib/task-list";
import { CHAT_FILE_ICON_BUTTON } from "./chat-file-icon";

const useTaskListStore = create<{
  items: TaskItem[] | null;
  running: boolean;
}>(() => ({ items: null, running: false }));

export function useTaskList(): TaskItem[] | null {
  return useTaskListStore((state) => state.items);
}

export function useTaskListRunning(): boolean {
  return useTaskListStore((state) => state.running);
}

export function TaskListBridge() {
  const running = useAuiState(({ thread }) => thread.isRunning);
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
  useEffect(() => useTaskListStore.setState({ running }), [running]);
  useEffect(() => () => useTaskListStore.setState({ items: null }), []);
  return null;
}

/** `running` false: the turn ended mid-step, so the step it was on waits rather than spins. */
function StepIcon({
  status,
  running,
}: { status: TaskItem["status"]; running: boolean }) {
  if (status === "in_progress" && running)
    return <Spinner className="size-3.5 shrink-0" />;
  if (status === "in_progress")
    return (
      <HugeiconsIcon
        icon={PauseCircleIcon}
        strokeWidth={1.75}
        data-step-paused=""
        className="size-3.5 shrink-0 text-foreground"
      />
    );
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
  running,
  className,
}: { items: readonly TaskItem[]; running: boolean; className?: string }) {
  return (
    <ol className={cn("flex flex-col", className)}>
      {items.map((item, index) => (
        <li
          // biome-ignore lint/suspicious/noArrayIndexKey: the model resends the list; a step's place is its identity
          key={index}
          className={cn(
            "flex min-w-0 items-start gap-2.5 py-1.5 text-ui-13p5",
            item.status === "completed" &&
              "text-muted-foreground line-through decoration-muted-foreground/50",
            item.status === "in_progress" && "font-medium text-foreground",
          )}
        >
          <span className="flex h-5 items-center">
            <StepIcon status={item.status} running={running} />
          </span>
          <span dir="auto" className="min-w-0 flex-1 break-words">
            {item.step}
          </span>
        </li>
      ))}
    </ol>
  );
}

function HeaderAction({
  icon,
  label,
  onClick,
}: {
  icon: IconSvgElement;
  label: string;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className={CHAT_FILE_ICON_BUTTON}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

function PlanActions({ items }: { items: readonly TaskItem[] }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  const reset = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(
    () => () => {
      if (reset.current) clearTimeout(reset.current);
    },
    [],
  );
  const markdown = () => taskListMarkdown(items, t("browser.surfaces.plan"));
  const copy = async () => {
    if (!(await copyToClipboard(markdown()))) return;
    setCopied(true);
    if (reset.current) clearTimeout(reset.current);
    reset.current = setTimeout(() => setCopied(false), 1500);
  };
  const save = () =>
    downloadFile(markdown(), "to-dos.md", "text/markdown;charset=utf-8").catch(
      (error) => {
        if (!isDownloadCancelled(error))
          toast.error(t("browser.surfaces.planSaveFailed"));
      },
    );
  return (
    <div
      className="-me-1.5 flex shrink-0 items-center gap-0.5"
      data-plan-actions=""
    >
      <HeaderAction
        icon={copied ? Tick02Icon : Copy01Icon}
        label={
          copied
            ? t("browser.surfaces.planCopied")
            : t("browser.surfaces.planCopy")
        }
        onClick={() => void copy()}
      />
      <HeaderAction
        icon={Download01Icon}
        label={t("browser.surfaces.planSave")}
        onClick={() => void save()}
      />
    </div>
  );
}

export function PlanSection({
  items,
  running,
}: { items: readonly TaskItem[]; running: boolean }) {
  const t = useT();
  const progress = taskProgress(items);
  return (
    <section data-activity-plan="" className="group/plan flex flex-col px-3">
      <div className="flex items-center gap-2">
        <h3 className="min-w-0 flex-1 truncate text-ui-12 font-medium text-muted-foreground">
          {t("browser.surfaces.plan")}{" "}
          <span className="ms-1 tabular-nums">
            {t("browser.surfaces.tasksProgress", {
              done: progress.done,
              total: progress.total,
            })}
          </span>
        </h3>
        <div className="opacity-0 transition-opacity group-hover/plan:opacity-100 focus-within:opacity-100 [@media(any-pointer:coarse)]:opacity-100">
          <PlanActions items={items} />
        </div>
      </div>
      <TaskSteps items={items} running={running} />
    </section>
  );
}

export function TaskListPanel() {
  return <TodosView steps={useTaskList()} running={useTaskListRunning()} />;
}

export function TodosView({
  steps: items,
  running = true,
}: { steps: readonly TaskItem[] | null; running?: boolean }) {
  const t = useT();
  if (!items) {
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.planEmpty")}
      </div>
    );
  }
  const progress = taskProgress(items);
  return (
    <div className="flex size-full min-h-0 flex-col bg-background">
      <SurfaceHeader
        icon={CheckListIcon}
        title={t("browser.surfaces.plan")}
        subtitle={progress.current?.step}
        meta={t("browser.surfaces.tasksProgress", {
          done: progress.done,
          total: progress.total,
        })}
        actions={<PlanActions items={items} />}
      />
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
        <div
          aria-hidden={true}
          className="mb-2 h-1.5 overflow-hidden rounded-full bg-muted"
        >
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-500"
            style={{ width: `${(progress.done / progress.total) * 100}%` }}
          />
        </div>
        <TaskSteps items={items} running={running} />
      </div>
    </div>
  );
}

function TaskListGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={CheckListIcon} strokeWidth={1.75} {...props} />;
}

export const TaskListToolUI: ToolCallMessagePartComponent<{
  todos?: unknown;
}> = ({ args, status, toolCallId }) => {
  const t = useT();
  const items = parseTaskList(args);
  const progress = items ? taskProgress(items) : null;
  return (
    <ToolFallbackRoot data-chat-tool-call={toolCallId}>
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
        {items ? (
          <TaskSteps items={items} running={status?.type === "running"} />
        ) : null}
      </ToolFallbackContent>
    </ToolFallbackRoot>
  );
};
