// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useLayoutEffect, useRef } from "react";

import { usePlatformStore } from "@/config/env";
import { TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { type ToolMenu, useCreateView } from "./create-store";

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  blocked?: string;
  dataTour?: string;
}

export const TRAIN_TOOL = {
  id: "train",
  label: "Train",
  icon: TestTubeOutlineIcon,
  dataTour: "create-train",
} satisfies CreateTool;

export function useTrainBlocked(): string | undefined {
  return usePlatformStore((s) => {
    if (!s.isTrainUnavailable() || s.capabilitiesUnknown()) return undefined;
    return s.chatOnlyReason === "no_torch" || s.chatOnlyReason === "no_gpu"
      ? "Training needs the full install."
      : "This install cannot train. Point at Train in the main sidebar to see why.";
  });
}

export interface ToolList {
  label: string;
  dataTour?: string;
  tools: readonly CreateTool[];
  value: string | null;
  onPick: (id: string) => void;
  fix?: { label: string; onClick: () => void };
  apart?: CreateTool & { onOpen: () => void };
}

const SURFACE =
  "create-pane bg-card shadow-[var(--composer-shadow)] [scrollbar-width:none]!";

// Always open, the names need room of their own.
const RAIL_NAMES =
  "has-[>[data-tool-menu=open]]:[--rail-names:calc(100px*var(--ui-space-scale,1))]";
export const TOOL_RAIL_PANE = `-mt-(--create-top) @[44rem]:tool-rail:[--tool-rail:calc(64px*var(--ui-space-scale,1)+var(--rail-names,0px))] ${RAIL_NAMES}`;
export const TOOL_RAIL_OVER = `-mt-(--create-top) [--wall-rail:0px] @[44rem]:tool-rail:[--tool-rail:calc(76px*var(--ui-space-scale,1)+var(--rail-names,0px))] ${RAIL_NAMES}`;

function ToolButtons({
  tools,
  value,
  onPick,
  fix,
  apart,
  rail = false,
  menu = "hover",
}: Omit<ToolList, "label" | "dataTour"> & {
  rail?: boolean;
  menu?: ToolMenu;
}) {
  const button = (tool: CreateTool, open: () => void) => {
    const on = value === tool.id;
    return (
      <button
        key={tool.id}
        data-tour={tool.dataTour}
        type="button"
        aria-pressed={on}
        aria-disabled={tool.blocked ? true : undefined}
        title={
          rail && menu === "closed"
            ? [tool.label, tool.blocked].filter(Boolean).join(": ")
            : tool.blocked
        }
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
            : cn(
                "hover:bg-wash-8 hover:text-foreground",
                rail ? "text-foreground" : "text-muted-foreground",
              ),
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
        <span className={rail ? RAIL_NAME[menu] : undefined}>{tool.label}</span>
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
              "shrink-0",
              rail
                ? "mx-2.5 my-0.5 h-px bg-wash-8"
                : "mx-0.5 h-4.5 w-px bg-border",
            )}
          />
          {button(apart, apart.onOpen)}
        </>
      )}
    </>
  );
}

const RAIL_NAME: Record<ToolMenu, string> = {
  open: "whitespace-nowrap pr-4",
  closed: "sr-only",
  hover:
    "max-w-0 overflow-hidden whitespace-nowrap opacity-0 transition-[max-width,padding,opacity] duration-200 ease-out group-hover/rail:max-w-32 group-hover/rail:pr-4 group-hover/rail:opacity-100 group-hover/rail:delay-75 group-focus-visible/tool:max-w-32 group-focus-visible/tool:pr-4 group-focus-visible/tool:opacity-100 motion-reduce:transition-none",
};

export function ToolRail({
  label,
  dataTour,
  floating = false,
  ...list
}: ToolList & {
  floating?: boolean;
}) {
  const menu = useCreateView((s) => s.toolMenu);
  return (
    <div
      data-tool-menu={menu}
      className={cn(
        "create-rail-clear pointer-events-none absolute top-(--create-top) z-30 hidden items-center py-2 @[44rem]:tool-rail:flex",
        floating
          ? "left-[calc(var(--create-edge)+12px*var(--ui-space-scale,1))]"
          : "left-(--create-edge)",
      )}
    >
      <div className="flex h-[min(100%,calc(353px*var(--ui-space-scale,1)))] items-start">
        <div
          role="toolbar"
          aria-orientation="vertical"
          aria-label={label}
          data-tour={dataTour}
          className={cn(
            "create-rail group/rail pointer-events-auto flex max-h-full flex-col gap-0.5 overflow-y-auto rounded-[26px] p-1.5",
            SURFACE,
            floating && "create-rail-over",
          )}
        >
          <ToolButtons {...list} rail={true} menu={menu} />
        </div>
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
