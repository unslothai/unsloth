// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import { ModalDragStrip } from "@/components/tauri/modal-drag-strip";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { setExpanded } from "@/lib/expanded-surface";
import { COMPOSER_SURFACE, MODAL_SURFACE, registerSurface, SIDEBAR_SURFACE } from "@/lib/surface-registry";
import { type ReactNode, type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useChatActive } from "../runtime-provider";

/** Safari before 17 can't raise an element. */
export const canExpand = typeof HTMLElement !== "undefined" && "showPopover" in HTMLElement.prototype;

const OPENED_ON_TOP = '[role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]';
const BLOCKING_SCREEN = "data-blocking-screen-open";
/** Where the keyboard may be besides the view: the window's title bar and the notices. */
const REACHABLE = '[data-slot="window-titlebar"], [data-window-chrome], [data-sonner-toaster]';

/** Raises the view into the browser's top layer, where it is. Moving it would restart a page inside. */
function raise(view: HTMLElement, close: () => void): () => void {
  const before = document.activeElement;
  view.popover = "manual";
  view.showPopover();
  view.focus({ preventScroll: true });
  const unregister = registerSurface(MODAL_SURFACE, view);
  const takeBack = setExpanded(view);

  // Only these are switched off: on WebKit, the whole chat would take seconds to restyle.
  const covered = Array.from(
    document.querySelectorAll<HTMLElement>(`${COMPOSER_SURFACE}, ${SIDEBAR_SURFACE}`),
  ).filter((element) => !element.inert);
  for (const element of covered) element.inert = true;

  // The desktop app draws the browser panel's page above everything unless a box on <body> covers it.
  const cover = document.createElement("div");
  cover.dataset.nativeCover = "";
  cover.style.cssText = "position:fixed;inset:0;pointer-events:none";
  document.body.append(cover);

  const keepFocus = (event: FocusEvent): void => {
    const target = event.target as Element;
    if (!view.contains(target) && !target.closest?.(REACHABLE)) view.focus({ preventScroll: true });
  };
  const closeOnEscape = (event: KeyboardEvent): void => {
    if (event.key !== "Escape" || event.isComposing) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    close();
  };
  // Dialogs and menus are added to <body>, below the top layer.
  const opened = new MutationObserver((changes) => {
    const added = changes.flatMap((change) => Array.from(change.addedNodes));
    if (
      document.documentElement.hasAttribute(BLOCKING_SCREEN) ||
      added.some((node) => node instanceof Element && (node.matches(OPENED_ON_TOP) || node.querySelector(OPENED_ON_TOP)))
    ) {
      close();
    }
  });
  document.addEventListener("focusin", keepFocus);
  window.addEventListener("keydown", closeOnEscape, true);
  opened.observe(document.body, { childList: true });
  opened.observe(document.documentElement, { attributes: true, attributeFilter: [BLOCKING_SCREEN] });

  return () => {
    opened.disconnect();
    window.removeEventListener("keydown", closeOnEscape, true);
    document.removeEventListener("focusin", keepFocus);
    cover.remove();
    for (const element of covered) element.inert = false;
    const hadFocus = view.contains(document.activeElement) || document.activeElement === document.body;
    // In this order: with the attribute gone first, the element would stay hidden.
    view.hidePopover();
    view.removeAttribute("popover");
    takeBack();
    unregister();
    if (hadFocus && before instanceof HTMLElement) before.focus({ preventScroll: true });
  };
}

type Expansion = {
  open: boolean;
  /** Its place in the reply, which stays as high while the view is open. */
  place: RefObject<HTMLDivElement | null>;
  height: number | undefined;
  expand: () => void;
  close: () => void;
};

export function useExpansion(): Expansion {
  const place = useRef<HTMLDivElement>(null);
  const [height, setHeight] = useState<number>();
  return {
    open: height !== undefined,
    place,
    height,
    expand: useCallback(() => setHeight(place.current?.getBoundingClientRect().height ?? 0), []),
    close: useCallback(() => setHeight(undefined), []),
  };
}

/** Shows its children in the reply, or in a view that fills the window below the title bar. */
export function LiveExpand({
  title,
  expansion: { open, place, height, close },
  buttons,
  children,
}: {
  title: string;
  expansion: Expansion;
  /** Beside Close. With their words, because tooltips would stay underneath. */
  buttons?: ReactNode;
  children: ReactNode;
}) {
  const t = useT();
  const chatActive = useChatActive();
  const view = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (open && view.current) return raise(view.current, close);
  }, [open, close]);
  // The title bar still leads to other pages.
  useEffect(() => {
    if (open && !chatActive) close();
  }, [open, chatActive, close]);

  return (
    <div ref={place} style={{ height }}>
      <div
        ref={view}
        className={open ? "aui-live-view" : undefined}
        role={open ? "dialog" : undefined}
        aria-modal={open || undefined}
        aria-label={open ? title : undefined}
        tabIndex={open ? -1 : undefined}
      >
        {open && (
          <div className="flex shrink-0 items-center gap-2 py-2 ps-4 pe-3">
            <ModalDragStrip />
            <div className="min-w-0 flex-1 truncate font-medium text-sm">
              <bdi>{title}</bdi>
            </div>
            {buttons}
            <Button size="sm" variant="outline" onClick={close}>
              {t("common.close")}
            </Button>
          </div>
        )}
        {children}
      </div>
    </div>
  );
}
