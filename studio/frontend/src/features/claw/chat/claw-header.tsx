// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type CSSProperties,
  type ReactElement,
  type ReactNode,
  useEffect,
  useRef,
} from "react";
import { toast } from "sonner";
import { Spinner } from "@/components/ui/spinner";
import { useBrowserStore } from "@/features/browser";
import { useClawPanelWidth } from "@/hooks/use-claw-panel-width";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { onAgentReopened } from "../agent-reopened";
import { newClawConversation } from "../api";
import { openApprovals } from "../events";
import { useClawStore } from "../store";
import { useNow } from "../use-now";
import { ClawAgentMenu } from "./claw-agent-menu";
import {
  ClawAvatar,
  SummaryToggle,
  useTogglePanel,
} from "./claw-side-panel";
import { elapsedLabel } from "./claw-state";
import { useClawView } from "./use-claw-view";

export function ClawHeader({
  browserToggle,
}: { showMeter: boolean; browserToggle: ReactNode }): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const { openConversation } = useClawView();
  const { shown, toggle: togglePanel } = useTogglePanel();
  const name = status?.name || t("claw.defaultName");
  const running = Boolean(status?.running);
  // The panel opens itself when the agent browses; the button only brings a closed one back.
  const hasPages = useBrowserStore((state) =>
    state.tabs.some((tab) => tab.chat === state.chat),
  );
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
  const newConversation = async (reuseEmpty = false) => {
    try {
      const { thread_id } = await newClawConversation(reuseEmpty);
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
  const reopened = useRef(() => {});
  reopened.current = () => {
    // Stopped, or waiting for an answer: the current conversation is the one to see.
    if (running && !openApprovals(status).length) void newConversation(true);
    else openConversation(null);
  };
  useEffect(() => onAgentReopened(() => reopened.current()), []);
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
        <ClawAgentMenu
          running={running}
          canToggle={canToggle}
          browser={browserToggle !== null}
          onNewConversation={() => void newConversation()}
        />
        {/* Hidden rather than absent: it holds the panel's shortcuts. */}
        <span className={hasPages ? "contents" : "hidden"}>{browserToggle}</span>
        {shown ? null : <SummaryToggle />}
      </div>
    </div>
  );
}
