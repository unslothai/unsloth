// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ScrollArea } from "radix-ui";
import {
  type ComponentProps,
  type KeyboardEvent,
  createContext,
  useLayoutEffect,
  useRef,
} from "react";

import { cn } from "@/lib/utils";

/** Draws its own bar in the popup's padding: a browser's covers the rows or takes their width. */
export function PopupList({
  between = true,
  className,
  children,
  ...list
}: ComponentProps<"div"> & {
  between?: boolean;
}) {
  const box = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const view = box.current;
    const chosen = view?.querySelector('[aria-checked="true"]');
    if (!(view && chosen)) return;
    const at = chosen.getBoundingClientRect();
    const all = view.getBoundingClientRect();
    if (at.bottom > all.bottom)
      view.scrollTop += at.top - all.top - (all.height - at.height) / 2;
  }, []);
  return (
    <ScrollArea.Root
      type="hover"
      scrollHideDelay={250}
      className={cn("-mr-2.5 flex min-h-0 flex-[0_1_auto] flex-col", between && "first:-mt-2 not-first:-mt-0.5 last:-mb-2 not-last:-mb-0.5", className)}
    >
      <ScrollArea.Viewport
        ref={box}
        tabIndex={-1}
        className="min-h-0 overscroll-contain pr-2.5 outline-none [&>div]:block!"
      >
        <div className={cn("grid gap-0.5", between && "py-2")} {...list}>
          {children}
        </div>
      </ScrollArea.Viewport>
      <ScrollArea.Scrollbar
        orientation="vertical"
        className="group/bar flex w-2.5 touch-none select-none justify-center py-1.5 data-[state=visible]:animate-in data-[state=visible]:fade-in-0 data-[state=hidden]:animate-out data-[state=hidden]:fade-out-0"
      >
        <ScrollArea.Thumb className="relative w-1.5! rounded-full bg-wash-20 transition-colors before:absolute before:-inset-x-0.5 before:inset-y-0 group-hover/bar:bg-wash-40 dark:bg-wash-25" />
      </ScrollArea.Scrollbar>
    </ScrollArea.Root>
  );
}

export const ClosePopup = createContext(() => {});

export const PICK = { "data-pick": "" };

export function popupKeys(event: KeyboardEvent<HTMLElement>) {
  const { key, target, currentTarget } = event;
  if (event.nativeEvent.isComposing) return;
  const typing = target instanceof HTMLInputElement;
  const rows = [
    ...currentTarget.querySelectorAll<HTMLElement>("[data-pick]:not(:disabled)"),
  ];
  if (rows.length === 0) return;
  if (typing && key === "Enter") {
    if (!target.value.trim()) return;
    event.preventDefault();
    rows[0].click();
    return;
  }
  const on = target as HTMLElement;
  const row = on.closest("[data-row]") ?? on;
  const now = rows.findIndex((one) => row.contains(one));
  const to =
    key === "ArrowDown"
      ? Math.min(now + 1, rows.length - 1)
      : key === "ArrowUp"
        ? now - 1
        : key === "Home" && !typing
          ? 0
          : key === "End" && !typing
            ? rows.length - 1
            : null;
  if (to === null || (typing && key === "ArrowUp")) return;
  event.preventDefault();
  const next = rows[to] ?? currentTarget.querySelector<HTMLElement>("input");
  next?.focus({ preventScroll: true });
  next?.scrollIntoView({ block: "nearest" });
}

/** On a touch screen the search field would bring up the keyboard over the list. */
export function popupFocus(event: Event) {
  if (!window.matchMedia("(pointer: coarse)").matches) return;
  event.preventDefault();
  (event.currentTarget as HTMLElement | null)?.focus();
}
