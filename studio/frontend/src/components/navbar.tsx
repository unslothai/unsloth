// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  DesktopTitlebarNavigation,
  shouldUseNativeMacWindowTitlebar,
} from "@/components/tauri/window-titlebar";
import { SidebarTrigger, useSidebar } from "@/components/ui/sidebar";
import { useRouterState } from "@tanstack/react-router";
import { type RefObject, useEffect, useRef, useState } from "react";

/** The page's heading once it has scrolled under the phone bar; null while the page still shows it. */
function useCoveredPageTitle(
  bar: RefObject<HTMLElement | null>,
): string | null {
  const pathname = useRouterState({ select: (s) => s.location.pathname });
  const [title, setTitle] = useState<string | null>(null);
  // biome-ignore lint/correctness/useExhaustiveDependencies: a new route brings a new heading.
  useEffect(() => {
    const inset = bar.current?.parentElement;
    if (!inset) return;
    const measure = () => {
      const headings = inset.getElementsByClassName("page-title");
      const heading = headings[headings.length - 1];
      const covered =
        heading &&
        heading.getBoundingClientRect().top < inset.getBoundingClientRect().top;
      setTitle(covered ? heading.textContent : null);
    };
    const frame = requestAnimationFrame(measure);
    // Captured: the Model hub scrolls a pane of its own.
    inset.addEventListener("scroll", measure, { capture: true, passive: true });
    return () => {
      cancelAnimationFrame(frame);
      inset.removeEventListener("scroll", measure, { capture: true });
    };
  }, [bar, pathname]);
  return title;
}

function PhoneBar() {
  const ref = useRef<HTMLElement>(null);
  const title = useCoveredPageTitle(ref);
  return (
    <header
      ref={ref}
      data-covering={title !== null || undefined}
      className="modal-pe-live pointer-events-none sticky top-0 z-[45] -mb-[calc(48px*var(--ui-space-scale,1))] flex h-[calc(48px*var(--ui-space-scale,1))] shrink-0 items-center gap-1 border-b border-transparent px-1 transition-colors duration-150 data-covering:pointer-events-auto data-covering:border-border/60 data-covering:bg-background"
    >
      <SidebarTrigger className="pointer-events-auto !size-[calc(40px*var(--ui-space-scale,1))]" />
      {title !== null && (
        // The page's own <h1> stays the one screen readers hear.
        <span
          aria-hidden="true"
          className="min-w-0 flex-1 truncate pl-1 pr-4 font-heading text-ui-17 font-semibold tracking-[-0.02em]"
        >
          {title}
        </span>
      )}
    </header>
  );
}

export function Navbar() {
  const { isMobile, pinned, peeking, togglePinned } = useSidebar();
  const [usesNativeMacTitlebar] = useState(shouldUseNativeMacWindowTitlebar);

  if (isMobile) return <PhoneBar />;

  return (
    <>
      <header className="modal-pe-live pointer-events-none absolute inset-x-0 top-0 z-40 h-[calc(48px*var(--ui-space-scale,1))]">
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
