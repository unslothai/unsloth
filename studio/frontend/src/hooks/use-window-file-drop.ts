// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { useEffect, useRef, useState } from "react";

/** Set on the root element meanwhile, so a page in a frame does not take the drag for itself (index.css). */
const DRAGGING = "data-file-drag";

/**
 * Takes files dropped anywhere in the window, where the browser would open them in a tab instead. A drop zone that
 * handles the event first keeps it. True while files that `accepts` would take are dragged over the window.
 */
export function useWindowFileDrop(enabled: boolean, accepts: () => boolean, onFiles: (files: File[]) => void): boolean {
  const [dragging, setDragging] = useState(false);
  const latest = useRef({ accepts, onFiles });
  latest.current = { accepts, onFiles };
  useEffect(() => {
    // The desktop app reads dropped files itself.
    if (!enabled || isTauri) return;
    let depth = 0;
    // An image or link picked up in Unsloth also carries files.
    let own = false;
    const incoming = (event: DragEvent) => !own && Boolean(event.dataTransfer?.types.includes("Files"));
    const end = () => {
      depth = 0;
      setDragging(false);
      document.documentElement.removeAttribute(DRAGGING);
    };
    const onStart = () => {
      own = true;
    };
    const onEnd = () => {
      own = false;
      end();
    };
    const onEnter = (event: DragEvent) => {
      if (!incoming(event)) return;
      depth += 1;
      document.documentElement.setAttribute(DRAGGING, "");
      setDragging(latest.current.accepts());
    };
    const onLeave = (event: DragEvent) => {
      if (!incoming(event)) return;
      depth -= 1;
      if (depth <= 0) end();
    };
    const onOver = (event: DragEvent) => {
      if (!incoming(event) || event.defaultPrevented) return;
      event.preventDefault();
      if (!latest.current.accepts() && event.dataTransfer) event.dataTransfer.dropEffect = "none";
    };
    const onDrop = (event: DragEvent) => {
      const files = incoming(event) && !event.defaultPrevented ? [...(event.dataTransfer?.files ?? [])] : [];
      end();
      if (files.length === 0) return;
      event.preventDefault();
      if (latest.current.accepts()) latest.current.onFiles(files);
    };
    const listeners = {
      dragstart: onStart,
      dragend: onEnd,
      dragenter: onEnter,
      dragleave: onLeave,
      dragover: onOver,
      drop: onDrop,
    };
    for (const [type, listener] of Object.entries(listeners)) window.addEventListener(type, listener as EventListener);
    // A drag dropped back outside, or cancelled over a frame, ends without a word; the next move says it is over.
    window.addEventListener("pointermove", onEnd);
    return () => {
      end();
      for (const [type, listener] of Object.entries(listeners)) window.removeEventListener(type, listener as EventListener);
      window.removeEventListener("pointermove", onEnd);
    };
  }, [enabled]);
  return dragging;
}
