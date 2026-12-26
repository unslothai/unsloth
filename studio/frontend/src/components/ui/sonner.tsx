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
import { createLoadingToastIcon } from "@/lib/toast";
import { cornerInsetScope } from "@/lib/toast-offset";
import { useSyncExternalStore } from "react";
import { Toaster as Sonner, type ToasterProps } from "sonner";

// Sonner's own mobile breakpoint: below it, toasts span the screen width.
const PHONE_QUERY = "(max-width: 600px)";

function subscribePhone(callback: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const mql = window.matchMedia(PHONE_QUERY);
  mql.addEventListener("change", callback);
  return () => mql.removeEventListener("change", callback);
}

function isPhoneWidth(): boolean {
  if (typeof window === "undefined") return false;
  return window.matchMedia(PHONE_QUERY).matches;
}

// On a phone a description is cut to two lines (index.css); a tap on the
// toast shows the whole text, and a second tap cuts it again.
function toggleFullTextOnTap(scope: HTMLElement): () => void {
  const onClick = (event: MouseEvent) => {
    const target = event.target as Element | null;
    if (typeof target?.closest !== "function") return;
    const toast = target.closest("[data-sonner-toast]");
    if (!toast || !scope.contains(toast)) return;
    if (target.closest("a,button,[data-button],[data-close-button],[data-cancel]")) {
      return;
    }
    if (!window.matchMedia(PHONE_QUERY).matches) return;
    if (window.getSelection()?.toString()) return;
    toast.toggleAttribute("data-full-text");
  };
  scope.addEventListener("click", onClick);
  return () => scope.removeEventListener("click", onClick);
}

// Sonner's setPointerCapture blocks selecting toast text.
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

function toasterScope(element: HTMLDivElement | null) {
  if (!element) return undefined;
  const releaseInsets = cornerInsetScope(element);
  const releaseLines = markMultilineToasts(element);
  const releaseTap = toggleFullTextOnTap(element);
  return () => {
    releaseInsets?.();
    releaseLines();
    releaseTap();
  };
}

const Toaster = ({ visibleToasts, ...props }: ToasterProps) => {
  const { resolved } = useTheme();
  // Full-width toasts stacked on a phone cover most of the chat: show the
  // newest one, and the next one once it closes.
  const phone = useSyncExternalStore(subscribePhone, isPhoneWidth, () => false);

  return (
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
            "--border-radius": "calc(var(--radius-lg) + 2px)",
            "--toast-close-button-start": "auto",
            "--toast-close-button-end": "12px",
            "--toast-close-button-transform": "none",
          } as React.CSSProperties
        }
        swipeDirections={[]}
        toastOptions={{
          classNames: {
            // Modals set pointer-events:none on body; toasts must not inherit.
            toast: "cn-toast modal-pe-live pointer-events-auto glass-card",
            description: "!text-muted-foreground",
          },
        }}
        {...props}
        visibleToasts={phone ? 1 : visibleToasts}
      />
    </div>
  );
};

export { Toaster };
