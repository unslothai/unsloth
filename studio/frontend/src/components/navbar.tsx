// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DesktopTitlebarNavigation,
  shouldUseCustomWindowTitlebar,
  shouldUseNativeMacWindowTitlebar,
} from "@/components/tauri/window-titlebar";
import { SidebarTrigger, useSidebar } from "@/components/ui/sidebar";
import { cn } from "@/lib/utils";
import { useState } from "react";

export function Navbar() {
  const { isMobile, pinned, peeking, togglePinned } = useSidebar();
  const [usesNativeMacTitlebar] = useState(shouldUseNativeMacWindowTitlebar);
  const [usesCustomTitlebar] = useState(shouldUseCustomWindowTitlebar);

  if (!isMobile) {
    return (
      <>
        <header className="modal-pe-live pointer-events-none absolute inset-x-0 top-0 z-40 h-[var(--studio-chat-header-height,48px)]">
          {usesNativeMacTitlebar && (
            <div
              data-tauri-drag-region
              aria-hidden="true"
              className="pointer-events-auto absolute inset-x-0 top-0 h-[var(--studio-mac-titlebar-height,34px)] select-none"
            />
          )}
        </header>

        {usesNativeMacTitlebar && !pinned && !peeking && (
          <DesktopTitlebarNavigation
            expanded={false}
            onToggleSidebar={togglePinned}
            className="modal-pe-live pointer-events-auto absolute left-[calc(var(--studio-mac-traffic-light-inset,78px)+calc(6px*var(--ui-space-scale,1)))] top-px z-[60]"
          />
        )}
      </>
    );
  }
  // Under Windows text scaling, sit inside the custom titlebar band rather than under its z-[70].
  return (
    <header
      className={cn(
        "modal-pe-live absolute top-0 inset-x-0 pointer-events-none",
        usesCustomTitlebar
          ? "z-[80] h-[var(--studio-custom-titlebar-height,34px)]"
          : "z-[45] h-[var(--studio-chat-header-height,48px)]",
      )}
    >
      <div
        className={cn(
          "flex h-full",
          usesCustomTitlebar
            ? "items-center pl-3"
            : usesNativeMacTitlebar
              ? "items-start pt-[calc(5px*var(--ui-space-scale,1))] pl-[calc(var(--studio-mac-traffic-light-inset,78px)+calc(6px*var(--ui-space-scale,1)))]"
              : "items-start pt-[calc(5px*var(--ui-space-scale,1))] pl-2",
        )}
      >
        <SidebarTrigger
          className={cn(
            "pointer-events-auto",
            usesCustomTitlebar
              ? "!size-[calc(34px*var(--ui-space-scale,1))]"
              : "!size-[calc(34px*var(--ui-space-scale,1))]",
          )}
        />
      </div>
    </header>
  );
}
