// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MinusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ReactElement } from "react";
import { Spinner } from "@/components/ui/spinner";
import { Tick02Icon } from "@/lib/tick-icon";
import { cn } from "@/lib/utils";
import type { TaskState } from "./activity-tasks";

export type TaskMarkKind = TaskState | "check" | "undo";

const FILL: Record<Exclude<TaskMarkKind, "working" | "open">, { icon: IconSvgElement; stroke: number; color: string }> = {
  attention: { icon: MinusSignIcon, stroke: 3.5, color: "bg-amber-400 text-white" },
  done: { icon: Tick02Icon, stroke: 3, color: "bg-foreground text-background" },
  check: { icon: Tick02Icon, stroke: 3, color: "bg-muted-foreground/50 text-background" },
  undo: { icon: MinusSignIcon, stroke: 3.5, color: "bg-foreground text-background" },
};

export function TaskMark({ kind, className }: { kind: TaskMarkKind; className?: string }): ReactElement {
  const shape = cn("flex size-3.5 shrink-0 items-center justify-center rounded-full", className);
  if (kind === "working") return <Spinner className={cn("size-3.5 shrink-0", className)} />;
  if (kind === "open") return <span className={cn(shape, "border-[1.5px] border-muted-foreground/45")} />;
  const fill = FILL[kind];
  return (
    <span className={cn(shape, fill.color)}>
      <HugeiconsIcon icon={fill.icon} strokeWidth={fill.stroke} className="size-2.5" />
    </span>
  );
}
