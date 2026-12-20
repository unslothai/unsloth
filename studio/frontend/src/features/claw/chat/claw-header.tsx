// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  ArrowRight01Icon,
  Clock01Icon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
  PowerIcon,
  Settings01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type CSSProperties,
  type ReactElement,
  type ReactNode,
  cloneElement,
  isValidElement,
} from "react";
import { toast } from "sonner";
import { HEADER_ICON_BUTTON } from "@/components/media-page-link";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Spinner } from "@/components/ui/spinner";
import { useClawPanelWidth } from "@/hooks/use-claw-panel-width";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { newClawConversation } from "../api";
import { useClawStore } from "../store";
import { useNow } from "../use-now";
import {
  ClawAvatar,
  SummaryToggle,
  useOpenPanel,
  useTogglePanel,
} from "./claw-side-panel";
import { elapsedLabel } from "./claw-state";
import { useClawLifecycle } from "./use-claw-lifecycle";
import { useClawView } from "./use-claw-view";

const MENU = "menu-soft-surface w-52 rounded-2xl border-0 ring-0";

export function ClawHeader({
  browserToggle,
}: { showMeter: boolean; browserToggle: ReactNode }): ReactElement {
  const t = useT();
  const ICON_BUTTON = cn(
    HEADER_ICON_BUTTON,
    "rounded-full aria-expanded:bg-nav-surface-hover",
  );
  const status = useClawStore((state) => state.status);
  const { pane, setPane, openConversation } = useClawView();
  const { busy, start, stop } = useClawLifecycle();
  const openPanel = useOpenPanel();
  const { shown, toggle: togglePanel } = useTogglePanel();
  const name = status?.name || t("claw.defaultName");
  const running = Boolean(status?.running);
  const canToggle = !(status && !status.configured && !status.running);
  const turnActive = Boolean(status?.turn.active);
  const now = useNow(turnActive ? 1000 : null);
  const working =
    turnActive &&
    status?.turn.started_at &&
    now - status.turn.started_at > 20_000
      ? t("claw.status.working", {
          time: elapsedLabel(status.turn.started_at, now),
        })
      : turnActive
        ? t("claw.status.workingShort")
        : null;
  const newConversation = async () => {
    try {
      const { thread_id } = await newClawConversation();
      useClawStore.setState((store) =>
        store.status ? { status: { ...store.status, thread_id } } : {},
      );
      openConversation(null);
    } catch (error) {
      toast.error(t("claw.actions.newFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
    }
  };
  const panelLabel = t("claw.panel.summary");
  const { width: panelWidth, scale: panelScale } = useClawPanelWidth();

  return (
    <div
      className={cn(
        "pointer-events-auto grid h-[var(--studio-chat-control-height,34px)] w-full min-w-0 grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-3 pl-[calc(6px*var(--ui-space-scale,1))]",
        shown && "md:pr-[var(--claw-panel-live-width,var(--claw-panel-width))]",
      )}
      style={{ "--claw-panel-width": `${panelWidth * panelScale}px` } as CSSProperties}
      data-claw-header=""
    >
      <div className="flex min-w-0 items-center">
        {working ? (
          <span className="flex min-w-0 items-center gap-1.5 truncate pl-2 text-ui-13 text-muted-foreground">
            <Spinner className="size-3 shrink-0" />
            {working}
          </span>
        ) : null}
      </div>
      <div className="relative h-full w-24">
        {shown ? null : (
          <button
            type="button"
            onClick={togglePanel}
            className="group/avatar absolute top-[calc(-2px*var(--ui-space-scale,1))] left-1/2 flex -translate-x-1/2 cursor-pointer flex-col items-center focus-visible:outline-none"
            aria-label={panelLabel}
            aria-expanded={shown}
            title={panelLabel}
            data-claw-identity=""
          >
            <span className="transition-transform duration-200 group-hover/avatar:scale-105">
              <ClawAvatar size="sm" />
            </span>
            <span className="-mt-1 flex max-w-40 items-center gap-0.5 rounded-full bg-muted py-0.5 pr-1.5 pl-2.5 text-ui-13 font-medium text-foreground shadow-sm ring-1 ring-background transition-colors group-hover/avatar:bg-accent group-focus-visible/avatar:ring-ring">
              <span className="truncate">{name}</span>
              <HugeiconsIcon
                icon={ArrowRight01Icon}
                strokeWidth={2}
                className={cn(
                  "size-3 shrink-0 text-muted-foreground transition-transform",
                  shown && "rotate-180",
                )}
              />
            </span>
          </button>
        )}
      </div>
      <div className="flex min-w-0 items-center justify-end gap-1">
        <DropdownMenu>
          <DropdownMenuTrigger asChild={true}>
            <button
              type="button"
              className={ICON_BUTTON}
              aria-label={t("claw.tabs.label")}
              title={t("claw.tabs.label")}
            >
              <HugeiconsIcon
                icon={MoreHorizontalIcon}
                strokeWidth={2.25}
                className="size-icon"
              />
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className={MENU}>
            {running ? (
              <DropdownMenuItem
                onSelect={() => void newConversation()}
                title={t("claw.actions.newTooltip")}
              >
                <HugeiconsIcon
                  icon={PencilEdit02Icon}
                  strokeWidth={1.75}
                  className="size-4"
                />
                {t("claw.actions.new")}
              </DropdownMenuItem>
            ) : null}
            <DropdownMenuItem onSelect={() => openPanel("jobs")}>
              <HugeiconsIcon
                icon={Clock01Icon}
                strokeWidth={1.75}
                className="size-4"
              />
              {t("claw.tabs.jobs")}
            </DropdownMenuItem>
            <DropdownMenuItem onSelect={() => openPanel("settings")}>
              <HugeiconsIcon
                icon={Settings01Icon}
                strokeWidth={1.75}
                className="size-4"
              />
              {t("claw.tabs.settings")}
            </DropdownMenuItem>
            {canToggle ? (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem
                  disabled={busy !== null || !status}
                  onSelect={() => void (running ? stop() : start())}
                  className={
                    running
                      ? "text-destructive focus:text-destructive"
                      : undefined
                  }
                  title={t(
                    running
                      ? "claw.actions.stopHint"
                      : "claw.actions.startHint",
                  )}
                >
                  <HugeiconsIcon
                    icon={PowerIcon}
                    strokeWidth={1.75}
                    className="size-4"
                  />
                  {t(running ? "claw.actions.stop" : "claw.actions.start", {
                    name,
                  })}
                </DropdownMenuItem>
              </>
            ) : null}
          </DropdownMenuContent>
        </DropdownMenu>
        {isValidElement<{ ariaLabel?: string; className?: string }>(
          browserToggle,
        )
          ? cloneElement(browserToggle, {
              ariaLabel: t("claw.header.browserPanel", { name }),
              className: "rounded-full",
            })
          : browserToggle}
        {shown ? null : <SummaryToggle />}
      </div>
    </div>
  );
}
