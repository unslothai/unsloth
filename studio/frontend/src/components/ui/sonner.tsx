// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Alert02Icon,
  CheckmarkCircle02Icon,
  InformationCircleIcon,
  CancelCircleIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useTheme } from "@/features/settings/stores/theme-store";
import { isExpanded, subscribeExpanded } from "@/lib/expanded-surface";
import { createLoadingToastIcon } from "@/lib/toast";
import { cornerInsetScope } from "@/lib/toast-offset";
import { Toaster as Sonner, type ToasterProps } from "sonner";

// Sonner's setPointerCapture blocks text selection; swallow pointerdown on toast text only.
const handleToastPointerDownCapture = (
  event: React.PointerEvent<HTMLDivElement>,
) => {
  const target = event.target as Element | null;
  if (typeof target?.closest !== "function") return;
  if (!target.closest("[data-sonner-toast]")) return;
  if (
    target.closest("button,[data-button],[data-close-button],[data-cancel]")
  ) {
    return;
  }
  event.stopPropagation();
};

// Sonner has no line count, so multi-line toasts are tagged for CSS to place their icon.
function markMultilineToasts(scope: HTMLElement): () => void {
  const sized = new ResizeObserver((entries) => {
    for (const { target } of entries) {
      const toast = target.closest("[data-sonner-toast]");
      const text = target.querySelector("[data-title], [data-description]");
      if (!(toast && text)) continue;
      const line = Number.parseFloat(getComputedStyle(text).lineHeight);
      toast.toggleAttribute(
        "data-multiline",
        target.getBoundingClientRect().height > line * 1.5,
      );
    }
  });
  const observed = new Set<Element>();
  const watch = () => {
    for (const content of observed) {
      if (!scope.contains(content)) {
        sized.unobserve(content);
        observed.delete(content);
      }
    }
    for (const content of scope.querySelectorAll("[data-sonner-toast] [data-content]")) {
      if (!observed.has(content)) {
        sized.observe(content);
        observed.add(content);
      }
    }
  };
  watch();
  const added = new MutationObserver(watch);
  added.observe(scope, { childList: true, subtree: true });
  return () => {
    added.disconnect();
    sized.disconnect();
    observed.clear();
  };
}

const RAISED = {
  display: "block",
  position: "fixed",
  inset: "0",
  width: "auto",
  height: "auto",
  margin: "0",
  padding: "0",
  border: "0",
  overflow: "visible",
  color: "inherit",
  background: "none",
  "pointer-events": "none",
};

// An expanded drawing or page is in the browser's top layer, above every z-index. Raised after it,
// the notices are above it. The scope also holds the insets of toast-offset.ts, which stay.
function raiseOverExpanded(scope: HTMLElement): () => void {
  const lower = () => {
    if (!scope.popover) return;
    scope.hidePopover();
    scope.removeAttribute("popover");
    for (const name of Object.keys(RAISED)) scope.style.removeProperty(name);
    scope.style.display = "contents";
  };
  const update = () => {
    lower();
    if (!isExpanded()) return;
    for (const [name, value] of Object.entries(RAISED)) scope.style.setProperty(name, value);
    scope.popover = "manual";
    scope.showPopover();
  };
  const unsubscribe = subscribeExpanded(update);
  return () => {
    unsubscribe();
    lower();
  };
}

function toasterScope(element: HTMLDivElement | null) {
  if (!element) return undefined;
  const releaseInsets = cornerInsetScope(element);
  const releaseLines = markMultilineToasts(element);
  const releaseTopLayer = raiseOverExpanded(element);
  return () => {
    releaseInsets?.();
    releaseLines();
    releaseTopLayer();
  };
}

const Toaster = ({ ...props }: ToasterProps) => {
  // Use the resolved mode so data-sonner-theme matches the class on <html>.
  const { resolved } = useTheme();

  return (
    // display:contents adds no box; only carries the selection-fix handler.
    // biome-ignore lint/a11y/noStaticElementInteractions: capture-only guard, not interactive
    <div
      ref={toasterScope}
      style={{ display: "contents" }}
      onPointerDownCapture={handleToastPointerDownCapture}
    >
      <Sonner
        theme={resolved}
        className="toaster group"
        duration={5000}
        icons={{
          success: (
            <HugeiconsIcon
              icon={CheckmarkCircle02Icon}
              strokeWidth={2}
              className="size-4"
            />
          ),
          info: (
            <HugeiconsIcon
              icon={InformationCircleIcon}
              strokeWidth={2}
              className="size-4"
            />
          ),
          warning: (
            <HugeiconsIcon
              icon={Alert02Icon}
              strokeWidth={2}
              className="size-4"
            />
          ),
          error: (
            <HugeiconsIcon
              icon={CancelCircleIcon}
              strokeWidth={2}
              className="size-4"
            />
          ),
          loading: createLoadingToastIcon(),
        }}
        style={
          {
            "--normal-bg": "var(--popover)",
            "--normal-text": "var(--popover-foreground)",
            "--normal-border": "transparent",
            // Just above the compact-box tier; at --radius-xl a two-line toast reads as a capsule.
            "--border-radius": "calc(var(--radius-lg) + 2px)",
            // Sonner defaults the close button to the outer edge; the horizontal override stays
            // here.
            "--toast-close-button-start": "auto",
            "--toast-close-button-end": "12px",
            "--toast-close-button-transform": "none",
          } as React.CSSProperties
        }
        swipeDirections={[]}
        toastOptions={{
          classNames: {
            // an open modal dialog sets pointer-events:none on body, which toasts would otherwise inherit.
            toast: "cn-toast modal-pe-live pointer-events-auto glass-card",
            description: "!text-muted-foreground",
          },
        }}
        {...props}
      />
    </div>
  );
};

export { Toaster };
