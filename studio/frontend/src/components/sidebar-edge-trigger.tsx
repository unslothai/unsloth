// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { shouldUseCustomWindowTitlebar } from "@/components/tauri/window-titlebar";
import { PanelResizeHandle } from "@/components/ui/panel-resize-handle";
import { useSidebar } from "@/components/ui/sidebar";
import {
  SIDEBAR_WIDTH_MIN,
  clampSidebarWidth,
  useSidebarWidth,
} from "@/hooks/use-sidebar-width";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { cn } from "@/lib/utils";
import { type ReactElement, useRef, useState } from "react";

export function SidebarEdgeTrigger({
  className,
}: {
  className?: string;
}): ReactElement | null {
  const t = useT();
  const ref = useRef<HTMLDivElement>(null);
  const [usesCustomTitlebar] = useState(shouldUseCustomWindowTitlebar);
  const {
    isMobile,
    openMobile,
    peeking,
    pinned,
    setPeeking,
    toggleSidebar,
  } = useSidebar();
  const {
    width,
    scale: widthScale,
    stored: storedWidth,
    max: maxWidth,
    setWidth,
    resetWidth,
  } = useSidebarWidth();
  // Held until release, or minimum width unmounts this handle.
  const [holding, setHolding] = useState(false);
  const release = () => setHolding(false);

  const sidebarShowing = isMobile ? openMobile : pinned;
  if (!isTauri) {
    return null;
  }

  return (
    <div
      ref={ref}
      className="contents"
      onPointerDownCapture={(event) => {
        if (event.button === 0) setHolding(true);
      }}
      onPointerUp={release}
      onPointerCancel={release}
      onLostPointerCapture={release}
      onFocus={() => setPeeking(true)}
      onBlur={() => setPeeking(false)}
    >
      {(!sidebarShowing || holding) && (
        <PanelResizeHandle
          edge="right"
          open={pinned}
          width={width}
          stored={storedWidth}
          min={SIDEBAR_WIDTH_MIN}
          max={maxWidth}
          scale={widthScale}
          clamp={clampSidebarWidth}
          setWidth={setWidth}
          resetWidth={resetWidth}
          onToggle={toggleSidebar}
          measure={() => (peeking ? width : 0)}
          target={() =>
            ref.current?.closest<HTMLElement>('[data-slot="sidebar-wrapper"]') ??
            null
          }
          cssVar="--sidebar-width"
          rootVar="--studio-sidebar-live-width"
          scopedTarget={() =>
            ref.current
              ?.closest<HTMLElement>('[data-slot="sidebar-wrapper"]')
              ?.querySelector<HTMLElement>('[data-slot="sidebar"]') ?? null
          }
          rootVarTargets={() =>
            Array.from(
              document.querySelectorAll<HTMLElement>(
                "[data-titlebar-live-width-scope]",
              ),
            )
          }
          label={t("shell.aria.resizeSidebar")}
          toggleLabel={t("shell.aria.openSidebar")}
          hideTooltip={true}
          onHoverChange={setPeeking}
          dataSlot="sidebar-edge-trigger"
          className={cn(
            // `block` beats the handle's `hidden sm:block`.
            "fixed bottom-0 left-0 right-auto top-[var(--studio-desktop-titlebar-height,48px)] z-[55] block",
            // Undecorated windows hit-test resize borders in content.
            usesCustomTitlebar ? "w-3" : "w-0.5",
            "after:hidden",
            "focus-visible:bg-sidebar-ring/60",
            "cursor-col-resize!",
            className,
          )}
        />
      )}
    </div>
  );
}
