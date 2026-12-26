// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useEffect, useRef } from "react";

const OWN_KEYS =
  "input, textarea, select, video, audio, [contenteditable]:not([contenteditable=false]), [role=slider], [role=radiogroup], [role=menu], [role=listbox], [role=tablist], [role=dialog]";
const OVERLAY = "[role=dialog], [role=alertdialog], [role=menu], [role=listbox]";

export interface GalleryKeyActions {
  step: (delta: 1 | -1) => void;
  /** To the row above or below. False leaves the key to scrolling. */
  row: (delta: 1 | -1) => boolean;
  remove: () => void;
  escape: () => boolean;
}

export function useGalleryKeys(enabled: boolean, strip: RefObject<HTMLElement | null>, actions: GalleryKeyActions): void {
  const latest = useRef(actions);
  useEffect(() => {
    latest.current = actions;
  });
  useEffect(() => {
    if (!enabled) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const target = event.target instanceof HTMLElement ? event.target : document.body;
      const inPane = strip.current?.closest("[data-gallery-pane]")?.contains(target) ?? false;
      if (!inPane && target !== document.body) return;
      if (target.closest(OWN_KEYS) || document.querySelector(OVERLAY)) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        latest.current.step(event.key === "ArrowLeft" ? -1 : 1);
      } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
        if (inPane && latest.current.row(event.key === "ArrowUp" ? -1 : 1)) event.preventDefault();
      } else if ((event.key === "Delete" || event.key === "Backspace") && inPane) {
        event.preventDefault();
        latest.current.remove();
      } else if (event.key === "Escape" && latest.current.escape()) {
        event.preventDefault();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enabled, strip]);
}
