// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useRouterState } from "@tanstack/react-router";
import { type CSSProperties, Fragment, useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react";

import { fetchDeviceType, hardwareCheckStarted, usePlatformStore } from "@/config/env";
import { openFullInstall } from "@/lib/full-install-prompt";
import { useEdgeFades } from "@/hooks/use-edge-fades";
import { useFullInstallBringsVideo, useFullInstallUpgrade } from "@/hooks/use-full-install-upgrade";
import { useT } from "@/i18n";
import { TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { type ToolMenu, useCreateView, useOnlyFavorites } from "./create-store";

export interface CreateTool {
  id: string;
  label: string;
  icon: IconSvgElement;
  blocked?: string;
  /** What helps with this tool's ``blocked``, in place of the list's own ``fix``. */
  fix?: { label: string; onClick: () => void };
  dataTour?: string;
  hint?: string;
  busy?: boolean;
  gap?: boolean;
  needsPyTorch?: boolean;
  /** The hardware was not looked at yet, so a click does that before it opens anything. */
  unchecked?: boolean;
}

export const TRAIN_TOOL = {
  id: "train",
  label: "Train",
  icon: TestTubeOutlineIcon,
  dataTour: "create-train",
} satisfies CreateTool;

type TrainedMedia = "images" | "video" | "audio";
type Platform = ReturnType<typeof usePlatformStore.getState>;

const NEEDS_PYTORCH = "Training needs PyTorch.";
const NEEDS_GPU = {
  audio: "Training a speech or transcription model needs an NVIDIA, AMD or Intel GPU that PyTorch supports.",
  video: "Training a video model needs an NVIDIA, AMD or Intel GPU that PyTorch supports.",
};

/** A Mac or a CPU trains text and SDXL, but the backend refuses speech and video there. */
const lacksGpuFor = (media: TrainedMedia, s: Platform): boolean =>
  media !== "images" && (s.deviceType === "mac" || s.cpuTraining);

export function useTrainBlocked(media: "images" | "audio"): string | undefined {
  return usePlatformStore((s) => {
    if (!s.isTrainUnavailable() || s.capabilitiesUnknown()) return undefined;
    if (media === "audio" && lacksGpuFor(media, s)) return NEEDS_GPU.audio;
    return s.chatOnlyReason === "no_torch" || s.chatOnlyReason === "no_gpu"
      ? (s.chatOnlyHint ?? NEEDS_PYTORCH)
      : "This install cannot train. Point at Train in the main sidebar to see why.";
  });
}

/** `refusal`: the server's reason against local video, which speaks of generating, not training. */
export function useVideoTrainBlocked(refusal: string | null): string | undefined {
  return usePlatformStore((s) => {
    if (s.capabilitiesUnknown()) return undefined;
    if (lacksGpuFor("video", s)) return NEEDS_GPU.video;
    if (s.chatOnlyHint) return s.chatOnlyHint;
    return s.chatOnlyReason === "no_torch" ? NEEDS_PYTORCH : (refusal ?? NEEDS_PYTORCH);
  });
}

export function useTrainNeedsPyTorch(media: TrainedMedia): boolean {
  return usePlatformStore(
    (s) => s.chatOnlyReason === "no_torch" && !s.capabilitiesUnknown() && !lacksGpuFor(media, s),
  );
}

/** With PyTorch installed, Images and Audio open Train without waiting; Video asks only where local video is refused. */
export function useTrainUnchecked(media: TrainedMedia): boolean {
  return usePlatformStore((s) => s.capabilitiesUnknown() && (media === "video" || s.lightInstall !== false));
}

export interface ToolList {
  label: string;
  /** Opened again once PyTorch is installed. */
  page: "/images" | "/video" | "/audio";
  dataTour?: string;
  tools: readonly CreateTool[];
  value: string | null;
  /** The open workflow, where one tool holds several. */
  workflow?: string;
  /** Something is being made: starting that drops a click that still waits. */
  making?: boolean;
  onPick: (id: string) => void;
  fix?: { label: string; onClick: () => void };
  apart?: CreateTool & { onOpen: () => void };
}

const SURFACE =
  "create-pane bg-card shadow-[var(--composer-shadow)] [scrollbar-width:none]!";

const RAIL_NAMES =
  "has-[>[data-tool-menu=open]]:[--rail-names:calc(100px*var(--ui-space-scale,1))]";
const RAIL_END =
  "beside:tool-rail:[--rail-end:calc(var(--tool-rail)+12px*var(--ui-space-scale,1))]";
const SINGLE_PANE =
  "in-data-single:[--dock-rail:0px] beside:in-data-single:[--tool-strip:max(calc(80px*var(--ui-space-scale,1)+var(--rail-names,0px)),calc(50%-55rem*var(--ui-space-scale,1)))]";
const TOOL_RAIL_PANE = `${SINGLE_PANE} -mt-(--create-top) beside:tool-rail:[--tool-rail:calc(64px*var(--ui-space-scale,1)+var(--rail-names,0px))] ${RAIL_END} ${RAIL_NAMES}`;
const TOOL_RAIL_OVER = `${SINGLE_PANE} -mt-(--create-top) [--wall-rail:0px] beside:tool-rail:[--tool-rail:calc(76px*var(--ui-space-scale,1)+var(--rail-names,0px))] ${RAIL_NAMES}`;

export function useToolRailPane(over = false): string {
  if (useOnlyFavorites()) return "-mt-(--create-top)";
  return over ? TOOL_RAIL_OVER : TOOL_RAIL_PANE;
}

/** A click that waits for the hardware check. It belongs to the page and workflow it was made on, which stay mounted when left. */
export function useHardwareCheck(page: ToolList["page"], workflow: string, making = false) {
  const onPage = useRouterState({ select: (s) => s.location.pathname.startsWith(page) });
  const favorites = useOnlyFavorites();
  const [checking, setChecking] = useState<string | null>(null);
  const pending = useRef<object | null>(null);
  const endCheck = () => {
    pending.current = null;
    setChecking(null);
  };
  const startCheck = (id: string) => {
    const request = {};
    pending.current = request;
    setChecking(id);
    void fetchDeviceType({ detectHardware: true })
      .catch(() => undefined)
      .then(() => {
        // A check that started is polled to its end by the sidebar; one that did not will never answer.
        if (pending.current !== request || !usePlatformStore.getState().capabilitiesUnknown() || hardwareCheckStarted()) return;
        endCheck();
        toast.error("Could not check this computer's hardware. Try again.", { id: "create-tool" });
      });
  };
  // biome-ignore lint/correctness/useExhaustiveDependencies: leaving any of them drops the click
  useEffect(() => endCheck, [onPage, workflow, favorites]);
  // biome-ignore lint/correctness/useExhaustiveDependencies: only the start of it drops the click
  useEffect(() => {
    if (making) endCheck();
  }, [making]);
  return { checking, pending, startCheck, endCheck };
}

function ToolButtons({
  page,
  tools,
  value,
  workflow = value ?? "",
  making = false,
  onPick,
  fix,
  apart,
  rail = false,
  menu = "hover",
}: Omit<ToolList, "label" | "dataTour"> & {
  rail?: boolean;
  menu?: ToolMenu;
}) {
  const t = useT();
  const canInstallForTraining = useFullInstallUpgrade() !== null;
  const canInstallForVideo = useFullInstallBringsVideo() !== null;
  const asksForPyTorch = (tool: CreateTool) =>
    Boolean(tool.blocked && tool.needsPyTorch && (tool === apart ? canInstallForTraining : canInstallForVideo));
  const { checking, pending, startCheck, endCheck } = useHardwareCheck(page, workflow, making);
  const press = (tool: CreateTool) => {
    endCheck();
    if (tool.unchecked) startCheck(tool.id);
    else if (asksForPyTorch(tool)) openFullInstall(page, undefined, tool === apart);
    else if (tool.blocked) toast.info(tool.blocked, { id: "create-tool", action: tool === apart ? undefined : (tool.fix ?? fix) });
    else if (tool === apart) apart.onOpen();
    else onPick(tool.id);
  };
  const waiting = checking === null ? undefined : [...tools, ...(apart ? [apart] : [])].find(({ id }) => id === checking);
  const checked = waiting !== undefined && !waiting.unchecked;
  const finishCheck = useEffectEvent(() => {
    if (pending.current && waiting) press(waiting);
  });
  useEffect(() => {
    if (checked) finishCheck();
  }, [checked]);
  const button = (tool: CreateTool) => {
    const busy = tool.busy || tool === waiting;
    const hint = tool === waiting && tool === apart ? t("shell.navigation.trainChecking") : (tool.blocked ?? tool.hint);
    const opens = !tool.blocked || tool.unchecked || asksForPyTorch(tool);
    const on = value === tool.id;
    return (
      <button
        key={tool.id}
        data-tour={tool.dataTour}
        type="button"
        aria-pressed={on}
        aria-disabled={opens ? undefined : true}
        title={
          rail && menu === "closed"
            ? [tool.label, hint].filter(Boolean).join(": ")
            : hint
        }
        onClick={() => press(tool)}
        className={cn(
          "group/tool flex shrink-0 cursor-pointer items-center rounded-full text-ui-13 font-medium outline-none transition-colors focus-visible:ring-2 focus-visible:ring-ring",
          on
            ? "bg-foreground text-background"
            : cn(
                "hover:bg-wash-8 hover:text-foreground",
                rail ? "text-foreground" : "text-muted-foreground",
              ),
          !opens &&
            !on &&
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
        {busy && (
          <span className="size-1.5 animate-pulse rounded-full bg-primary">
            <span className="sr-only">, working</span>
          </span>
        )}
      </button>
    );
  };
  return (
    <>
      {tools.map((tool) => (
        <Fragment key={tool.id}>
          {tool.gap && !rail && (
            <span
              aria-hidden={true}
              className="mx-1 h-4.5 w-px shrink-0 bg-border"
            />
          )}
          {button(tool)}
        </Fragment>
      ))}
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
          {button(apart)}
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
  docked = true,
  menuKey = "toolMenu",
  ...list
}: ToolList & {
  floating?: boolean;
  docked?: boolean;
  menuKey?: "toolMenu" | "audioToolMenu";
}) {
  const menu = useCreateView((s) => s[menuKey]);
  const none = useOnlyFavorites();
  if (none) return null;
  return (
    <div
      data-tool-menu={menu}
      style={docked ? undefined : ({ "--dock": "var(--create-top)" } as CSSProperties)}
      className={cn(
        "create-rail-clear pointer-events-none absolute top-(--create-top) z-30 hidden items-center py-2 beside:tool-rail:flex",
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
          "create-rail group/rail pointer-events-auto flex max-h-full flex-col gap-0.5 overflow-y-auto rounded-[26px] p-1.5",
          SURFACE,
          floating && "create-rail-over",
        )}
      >
        <ToolButtons {...list} rail={true} menu={menu} />
      </div>
    </div>
  );
}

export function ToolBar({
  label,
  dataTour,
  className,
  ...list
}: ToolList & { className?: string }) {
  const ref = useRef<HTMLDivElement>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: the open tool scrolls into sight when it or the width changes
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const show = () => {
      const on = el.querySelector<HTMLElement>("[aria-pressed=true]");
      if (on)
        el.scrollLeft = on.offsetLeft - (el.clientWidth - on.offsetWidth) / 2;
    };
    show();
    const observer = new ResizeObserver(show);
    observer.observe(el);
    return () => observer.disconnect();
  }, [list.value]);
  const measure = useEdgeFades(ref, list.value);
  return (
    <div
      className={cn(
        "flex max-w-full overflow-hidden rounded-full p-1",
        SURFACE,
        className ?? "beside:tool-rail:hidden",
      )}
    >
      <div
        ref={ref}
        role="toolbar"
        aria-label={label}
        data-tour={dataTour}
        onScroll={measure}
        className="edge-fade-scroll relative flex min-w-0 items-center gap-0.5 overflow-x-auto rounded-full"
      >
        <ToolButtons {...list} />
      </div>
    </div>
  );
}
