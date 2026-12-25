// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Fragment, useLayoutEffect, useRef } from "react";

import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  /** Why it cannot run now; the button stays visible, greyed, and says so. */
  blocked?: string;
  /** Starts a new group. */
  apart?: boolean;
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
  "@[44rem]:tool-rail:[--tool-rail:calc(68px*var(--ui-space-scale,1))]";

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
      <Fragment key={tool.id}>
        {rail && tool.apart && (
          <span aria-hidden="true" className="mx-2.5 my-1 h-px bg-border" />
        )}
        <button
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
            "group/tool flex shrink-0 cursor-pointer items-center rounded-full text-ui-13 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
            on
              ? "bg-foreground text-background"
              : "text-muted-foreground hover:bg-wash-8 hover:text-foreground",
            tool.blocked &&
              "opacity-40 hover:bg-transparent hover:text-muted-foreground",
            rail
              ? "h-[calc(40px*var(--ui-space-scale,1))]"
              : "h-[calc(34px*var(--ui-space-scale,1))] gap-1.5 px-3",
          )}
        >
          <span
            className={cn(
              "grid shrink-0 place-items-center",
              rail && "size-[calc(40px*var(--ui-space-scale,1))]",
            )}
          >
            <HugeiconsIcon
              icon={tool.icon}
              strokeWidth={1.75}
              className={rail ? "size-4.5" : "size-icon"}
            />
          </span>
          <span className={rail ? RAIL_NAME : undefined}>{tool.label}</span>
        </button>
      </Fragment>
    );
  });
}

// The names open together under the pointer, or one at a time from the keyboard.
const RAIL_NAME =
  "max-w-0 overflow-hidden whitespace-nowrap opacity-0 transition-[max-width,padding,opacity] duration-200 ease-out group-hover/rail:max-w-32 group-hover/rail:pr-4 group-hover/rail:opacity-100 group-hover/rail:delay-75 group-focus-visible/tool:max-w-32 group-focus-visible/tool:pr-4 group-focus-visible/tool:opacity-100 motion-reduce:transition-none";

/** What the page can do, down its left side. A narrow pane, or a finger with nothing to hover, gets a ToolBar instead. */
export function ToolRail({ label, dataTour, ...list }: ToolList) {
  return (
    <div className="pointer-events-none absolute inset-y-0 left-4 z-30 hidden items-center py-2 @[44rem]:tool-rail:flex">
      <div
        role="toolbar"
        aria-orientation="vertical"
        aria-label={label}
        data-tour={dataTour}
        className={cn(
          "group/rail pointer-events-auto flex max-h-full flex-col gap-0.5 overflow-y-auto rounded-[26px] p-1.5",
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
        "relative flex max-w-full items-center gap-0.5 overflow-x-auto rounded-full p-1 @[44rem]:tool-rail:hidden",
        SURFACE,
      )}
    >
      <ToolButtons {...list} />
    </div>
  );
}
