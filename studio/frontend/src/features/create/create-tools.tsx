// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useEffect, useLayoutEffect, useRef } from "react";

import { TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  /** Why it cannot run now; the button stays visible, greyed, and says so. */
  blocked?: string;
  dataTour?: string;
}

export const TRAIN_TOOL = {
  id: "train",
  label: "Train",
  icon: TestTubeOutlineIcon,
  dataTour: "create-train",
} satisfies CreateTool;

interface ToolList {
  label: string;
  dataTour?: string;
  tools: readonly CreateTool[];
  value: string | null;
  onPick: (id: string) => void;
  fix?: { label: string; onClick: () => void };
  /** A page of its own, set apart after the tools. */
  apart?: CreateTool & { onOpen: () => void };
}

const SURFACE =
  "bg-card shadow-[var(--composer-shadow)] [scrollbar-width:none]!";

/** Goes on the pane that holds a ToolRail: under the top bar, with the room its content leaves beside it. */
export const TOOL_RAIL_PANE =
  "-mt-(--create-top) @[44rem]:tool-rail:[--tool-rail:calc(76px*var(--ui-space-scale,1))]";
/** The same where it floats over a wall of pictures, which then takes the whole width. */
export const TOOL_RAIL_OVER = `${TOOL_RAIL_PANE} [--wall-rail:0px]`;

function ToolButtons({
  tools,
  value,
  onPick,
  fix,
  apart,
  rail = false,
}: Omit<ToolList, "label" | "dataTour"> & { rail?: boolean }) {
  const button = (tool: CreateTool, open: () => void) => {
    const on = value === tool.id;
    return (
      <button
        key={tool.id}
        data-tour={tool.dataTour}
        type="button"
        aria-pressed={on}
        aria-disabled={tool.blocked ? true : undefined}
        title={tool.blocked}
        onClick={() =>
          tool.blocked
            ? toast.info(tool.blocked, {
                id: "create-tool",
                action: tool.id === apart?.id ? undefined : fix,
              })
            : open()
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
    );
  };
  return (
    <>
      {tools.map((tool) => button(tool, () => onPick(tool.id)))}
      {apart && (
        <>
          <span
            aria-hidden={true}
            className={cn(
              "shrink-0 bg-border",
              rail ? "mx-2.5 my-0.5 h-px" : "mx-0.5 h-4.5 w-px",
            )}
          />
          {button(apart, apart.onOpen)}
        </>
      )}
    </>
  );
}

// The names open together under the pointer, or one at a time from the keyboard.
const RAIL_NAME =
  "max-w-0 overflow-hidden whitespace-nowrap opacity-0 transition-[max-width,padding,opacity] duration-200 ease-out group-hover/rail:max-w-32 group-hover/rail:pr-4 group-hover/rail:opacity-100 group-hover/rail:delay-75 group-focus-visible/tool:max-w-32 group-focus-visible/tool:pr-4 group-focus-visible/tool:opacity-100 motion-reduce:transition-none";

/** What the page can do, down its left side. A narrow pane, or a finger with nothing to hover, gets a ToolBar instead. */
export function ToolRail({
  label,
  dataTour,
  floating = false,
  ...list
}: ToolList & {
  /** Over the pictures, stepping back while they scroll. */
  floating?: boolean;
}) {
  const place = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const rail = place.current;
    const pane = rail?.parentElement;
    if (!rail || !pane || !floating) return;
    let settle: number | undefined;
    const onScroll = (event: Event) => {
      if (!(event.target as Element).matches?.("[data-testid=media-wall]"))
        return;
      rail.dataset.scrolling = "";
      window.clearTimeout(settle);
      settle = window.setTimeout(() => delete rail.dataset.scrolling, 350);
    };
    pane.addEventListener("scroll", onScroll, { capture: true, passive: true });
    return () => {
      window.clearTimeout(settle);
      delete rail.dataset.scrolling;
      pane.removeEventListener("scroll", onScroll, { capture: true });
    };
  }, [floating]);
  return (
    <div
      ref={place}
      className={cn(
        "group/place pointer-events-none absolute top-(--create-top) bottom-0 z-30 hidden items-center py-2 @[44rem]:tool-rail:flex",
        floating
          ? "left-[calc(var(--create-edge)+12px*var(--ui-space-scale,1))]"
          : "left-(--create-edge)",
      )}
    >
      <div
        role="toolbar"
        aria-orientation="vertical"
        aria-label={label}
        data-tour={dataTour}
        className={cn(
          "group/rail pointer-events-auto flex max-h-full flex-col gap-0.5 overflow-y-auto rounded-[26px] p-1.5",
          SURFACE,
          floating &&
            "create-rail-over transition-opacity duration-200 group-data-scrolling/place:not-hover:not-focus-within:opacity-25",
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
