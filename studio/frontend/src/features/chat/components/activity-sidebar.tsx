// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import {
  ACTIVITY_SIDEBAR_WIDTH_MIN,
  clampActivitySidebarWidth,
  useActivitySidebarWidth,
} from "@/hooks/use-activity-sidebar-width";
import { useT } from "@/i18n";
import { type CSSProperties, useRef } from "react";
import {
  useActivitySidebar,
  useActivitySidebarFits,
} from "../stores/activity-sidebar-store";
import { ActivityPages, useActivityShown } from "./chat-files-menu";

const NOTHING = () => undefined;

export function useActivityDocked(): boolean {
  const shown = useActivityShown();
  const fits = useActivitySidebarFits();
  return useActivitySidebar((state) => state.open) && fits && shown;
}

/** The chat header's buttons lie over the title row, so none of them move when this opens. */
export function ActivitySidebar() {
  const t = useT();
  const page = useActivitySidebar((state) => state.page);
  const aside = useRef<HTMLElement>(null);
  const search = useRef<HTMLInputElement>(null);
  const { width, max, scale, stored, setWidth, resetWidth } =
    useActivitySidebarWidth();
  const title = t("chatFiles.summary.title");
  return (
    <aside
      ref={aside}
      aria-label={title}
      data-slot="activity-sidebar"
      style={
        { "--activity-sidebar-width": `${width * scale}px` } as CSSProperties
      }
      className="relative z-30 pt-[var(--studio-content-top-inset,0px)] flex min-h-0 w-(--activity-sidebar-width) shrink-0 flex-col border-panel-edge border-s bg-panel-surface font-heading text-panel-surface-fg"
    >
      <PanelResizeHandle
        edge="left"
        open={true}
        width={width}
        stored={stored}
        min={ACTIVITY_SIDEBAR_WIDTH_MIN}
        max={max}
        scale={scale}
        clamp={clampActivitySidebarWidth}
        setWidth={setWidth}
        resetWidth={resetWidth}
        onToggle={() => useActivitySidebar.setState({ open: false })}
        target={() => aside.current}
        cssVar="--activity-sidebar-width"
        measure={() =>
          (aside.current?.getBoundingClientRect().width ?? 0) / scale
        }
        label={t("chatFiles.summary.resize")}
        toggleLabel={title}
        collapseHint={t("shell.resize.collapse")}
        expandHint={t("shell.resize.expand")}
        dragHint={t("shell.resize.drag")}
        dataSlot="activity-sidebar-resize"
      />
      <div className="flex h-[var(--studio-chat-header-height,48px)] shrink-0 items-start ps-[calc(20px*var(--ui-space-scale,1))] pt-[var(--studio-chat-header-padding-top,11px)]">
        <h2 className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center font-semibold text-nav-fg text-ui-16 tracking-[0em] dark:tracking-[0.015em]">
          {title}
        </h2>
      </div>
      <ActivityPages
        page={page}
        onPage={(next) => useActivitySidebar.setState({ page: next })}
        onClose={NOTHING}
        search={search}
        docked={true}
      />
    </aside>
  );
}
