// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useLayoutEffect, useRef } from "react";

import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  /** Why it cannot run now; the button stays visible, greyed, and says so. */
  blocked?: string;
}

interface ToolList {
  label: string;
  dataTour?: string;
  tools: readonly CreateTool[];
  value: string | null;
  onPick: (id: string) => void;
  fix?: { label: string; onClick: () => void };
}

const SURFACE =
  "bg-card shadow-[var(--composer-shadow)] [scrollbar-width:none]";

/** Goes on the pane that holds a ToolRail: the room its wall or picture leaves beside it. */
export const TOOL_RAIL_PANE =
  "@[44rem]:[--tool-rail:calc(84px*var(--ui-space-scale,1))]";

function ToolButtons({
  tools,
  value,
  onPick,
  fix,
  rail = false,
}: Omit<ToolList, "label" | "dataTour"> & { rail?: boolean }) {
  return tools.map((tool) => {
    const on = value === tool.id;
    return (
      <button
        key={tool.id}
        type="button"
        aria-pressed={on}
        aria-disabled={tool.blocked ? true : undefined}
        title={tool.blocked}
        onClick={() =>
          tool.blocked
            ? toast.info(tool.blocked, { id: "create-tool", action: fix })
            : onPick(tool.id)
        }
        className={cn(
          "group/tool flex shrink-0 items-center font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
          on
            ? "text-foreground"
            : "text-muted-foreground hover:text-foreground",
          tool.blocked && "opacity-45 hover:text-muted-foreground",
          rail
            ? "w-full flex-col gap-1 rounded-2xl py-1 text-ui-11 leading-tight"
            : cn(
                "h-[calc(34px*var(--ui-space-scale,1))] gap-1.5 rounded-full px-3 text-ui-13",
                on && "bg-control-accent/15",
              ),
        )}
      >
        <span
          className={cn(
            "grid place-items-center transition-colors",
            on && "text-control-accent",
            rail &&
              "h-[calc(28px*var(--ui-space-scale,1))] w-[calc(46px*var(--ui-space-scale,1))] rounded-full",
            rail &&
              (on
                ? "bg-control-accent/15"
                : !tool.blocked && "group-hover/tool:bg-wash-8"),
          )}
        >
          <HugeiconsIcon
            icon={tool.icon}
            strokeWidth={on ? 2 : 1.75}
            className="size-icon"
          />
        </span>
        {tool.label}
      </button>
    );
  });
}

/** What the page can do, down its left side. A pane too narrow for it shows a ToolBar instead. */
export function ToolRail({ label, dataTour, ...list }: ToolList) {
  return (
    <div className="pointer-events-none absolute inset-y-0 left-4 z-20 hidden items-center py-2 @[44rem]:flex">
      <div
        role="toolbar"
        aria-orientation="vertical"
        aria-label={label}
        data-tour={dataTour}
        className={cn(
          "pointer-events-auto flex max-h-full w-[calc(70px*var(--ui-space-scale,1))] flex-col gap-1 overflow-y-auto rounded-3xl px-1 py-2.5",
          SURFACE,
        )}
      >
        <ToolButtons {...list} rail={true} />
      </div>
    </div>
  );
}

export function ToolBar({ label, dataTour, ...list }: ToolList) {
  const ref = useRef<HTMLDivElement>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the open tool scrolls into sight when it changes
  useLayoutEffect(() => {
    const el = ref.current;
    const on = el?.querySelector<HTMLElement>("[aria-pressed=true]");
    if (el && on)
      el.scrollLeft = on.offsetLeft - (el.clientWidth - on.offsetWidth) / 2;
  }, [list.value]);
  return (
    <div
      ref={ref}
      role="toolbar"
      aria-label={label}
      data-tour={dataTour}
      className={cn(
        "relative flex max-w-full items-center gap-0.5 overflow-x-auto rounded-full p-1 @[44rem]:hidden",
        SURFACE,
      )}
    >
      <ToolButtons {...list} />
    </div>
  );
}
