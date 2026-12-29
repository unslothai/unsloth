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
import { subscribeLocale, translate } from "@/i18n";
import { isExpanded, subscribeExpanded } from "@/lib/expanded-surface";
import { createLoadingToastIcon } from "@/lib/toast";
import { cornerInsetScope } from "@/lib/toast-offset";
import { Toaster as Sonner, type ToasterProps } from "sonner";

const stylePx = (element: HTMLElement, name: string) =>
  Number.parseFloat(element.style.getPropertyValue(name)) || 0;

// Sonner places toasts from heights it measures only when their content changes, not on a tap.
function shiftToasts(list: HTMLElement): void {
  let top = 0;
  for (const toast of list.querySelectorAll<HTMLElement>("[data-sonner-toast]")) {
    if (toast.dataset.removed === "true") continue;
    const shift = `${top - stylePx(toast, "--offset")}px`;
    if (toast.style.getPropertyValue("--toast-shift") !== shift) {
      toast.style.setProperty("--toast-shift", shift);
    }
    top += toast.getBoundingClientRect().height + stylePx(list, "--gap");
  }
}

function toggleFullTextOnTap(scope: HTMLElement): () => void {
  const toggle = (toast: HTMLElement) => {
    toast.dataset.fullText = String(toast.dataset.fullText !== "true");
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const target = event.target as HTMLElement | null;
    if (event.key === "Enter" && target?.matches?.("[data-sonner-toast]")) toggle(target);
  };
  const onClick = (event: MouseEvent) => {
    const target = event.target as Element | null;
    const toast = target?.closest?.<HTMLElement>("[data-sonner-toast]");
    if (!(target && toast)) return;
    if (target.closest("a,button")) return;
    if (window.getSelection()?.toString()) return;
    toggle(toast);
  };
  const changed = new MutationObserver(() => {
    if (!scope.querySelector("[data-full-text]")) return;
    for (const list of scope.querySelectorAll<HTMLElement>("[data-sonner-toaster]")) {
      shiftToasts(list);
    }
  });
  changed.observe(scope, {
    subtree: true,
    childList: true,
    characterData: true,
    attributeFilter: ["style", "data-full-text"],
  });
  scope.addEventListener("click", onClick);
  scope.addEventListener("keydown", onKeyDown);
  return () => {
    changed.disconnect();
    scope.removeEventListener("click", onClick);
    scope.removeEventListener("keydown", onKeyDown);
  };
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

// Sonner shares one close label across toasts and reuses the button on completion.
function labelLoadControls(scope: HTMLElement): void {
  for (const close of scope.querySelectorAll<HTMLButtonElement>("[data-close-button]")) {
    const toast = close.closest(".chat-model-load-toast");
    if (toast?.querySelector("[data-cancel]")) {
      const hide = translate("common.hide");
      if (close.title === hide) continue;
      close.dataset.hideLabel ??= close.getAttribute("aria-label") ?? "";
      close.setAttribute("aria-label", hide);
      close.title = hide;
    } else if (close.dataset.hideLabel !== undefined) {
      close.setAttribute("aria-label", close.dataset.hideLabel);
      delete close.dataset.hideLabel;
      close.removeAttribute("title");
    }
  }
}

function watchToasts(scope: HTMLElement): () => void {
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
    labelLoadControls(scope);
    for (const content of scope.querySelectorAll("[data-sonner-toast] [data-content]")) {
      if (!observed.has(content)) {
        sized.observe(content);
        observed.add(content);
      }
    }
  };
  watch();
  const unsubscribe = subscribeLocale(() => labelLoadControls(scope));
  const added = new MutationObserver(watch);
  added.observe(scope, { childList: true, subtree: true });
  return () => {
    unsubscribe();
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
  const releaseToasts = watchToasts(element);
  const releaseTopLayer = raiseOverExpanded(element);
  const releaseTap = toggleFullTextOnTap(element);
  return () => {
    releaseInsets?.();
    releaseToasts();
    releaseTopLayer();
    releaseTap();
  };
}

const Toaster = ({ ...props }: ToasterProps) => {
  const { resolved } = useTheme();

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
            "--normal-border":
              "color-mix(in srgb, var(--foreground) 10%, transparent)",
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
      />
    </div>
  );
};

export { Toaster };
