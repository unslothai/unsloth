// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useEffect, useRef, useState } from "react";

const OWN_KEYS =
  "input, textarea, select, video, audio, [contenteditable]:not([contenteditable=false]), [role=slider], [role=radiogroup], [role=menu], [role=listbox], [role=tablist], [role=dialog]";
const OVERLAY = "[role=dialog], [role=alertdialog], [role=menu], [role=listbox]";

export interface GalleryKeyActions {
  step: (delta: 1 | -1) => void;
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

export function followTile(strip: HTMLElement | null, id: string, focus = false): void {
  requestAnimationFrame(() => {
    const tile = strip?.querySelector<HTMLElement>(`[data-reorder-id="${CSS.escape(id)}"]`);
    if (!strip || !tile) return;
    tile.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (focus || strip.contains(document.activeElement)) tile.querySelector("button")?.focus({ preventScroll: true });
  });
}

export function useStripFill(
  strip: RefObject<HTMLElement | null>,
  hasMore: boolean,
  shown: number,
  loaded: number,
  loadMore: () => Promise<void>,
): void {
  useEffect(() => {
    const el = strip.current;
    if (hasMore && el && el.clientWidth > 0 && el.scrollWidth <= el.clientWidth + 1) void loadMore();
  }, [strip, hasMore, shown, loaded, loadMore]);
}

export function useSelectAll(
  on: boolean,
  hasMore: boolean,
  loaded: number,
  loadMore: () => Promise<void>,
  select: () => void,
): { selecting: boolean; selectAll: () => void } {
  const [selecting, setSelecting] = useState(false);
  const latest = useRef(select);
  useEffect(() => {
    latest.current = select;
  });
  // biome-ignore lint/correctness/useExhaustiveDependencies: each page that arrives asks for the next
  useEffect(() => {
    if (!selecting) return;
    if (!on) {
      setSelecting(false);
      return;
    }
    const finish = () => {
      setSelecting(false);
      latest.current();
    };
    if (!hasMore) {
      finish();
      return;
    }
    void loadMore();
    // A page that never comes must not hold the selection for good.
    const stalled = setTimeout(finish, 8_000);
    return () => clearTimeout(stalled);
  }, [selecting, on, hasMore, loaded, loadMore]);
  return { selecting, selectAll: () => setSelecting(true) };
}
