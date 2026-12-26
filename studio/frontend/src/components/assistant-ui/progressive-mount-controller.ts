// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const CHUNK_MESSAGES = 32;

const MOMENTUM_MS = 3000;

export function watchProgressiveScroll(
  viewport: EventTarget,
  now: () => number = () => performance.now(),
) {
  let resumeAt = now() + 300;
  let inputAt = Number.NEGATIVE_INFINITY;
  const pause = () => { resumeAt = now() + 300; };
  const onInput = () => { inputAt = now(); pause(); };
  // Stream autoscroll alone must not block mounting.
  const onScroll = () => { if (now() < resumeAt && now() - inputAt < MOMENTUM_MS) pause(); };
  const onKey = (event: Event) => {
    const key = event as KeyboardEvent;
    if (key.defaultPrevented || !["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " "].includes(key.key)) return;
    const target = key.target as HTMLElement | null;
    if (target?.isContentEditable || target?.closest?.("input, textarea, select")) return;
    onInput();
  };
  const listeners = { wheel: onInput, touchmove: onInput, keydown: onKey, scroll: onScroll };
  const inputTarget = (viewport as HTMLElement).ownerDocument ?? viewport;
  inputTarget.addEventListener("pointerdown", onInput, { capture: true, passive: true });
  inputTarget.addEventListener("beforeinput", pause, { capture: true, passive: true });
  inputTarget.addEventListener("compositionupdate", pause, { capture: true, passive: true });
  for (const [type, listener] of Object.entries(listeners)) {
    viewport.addEventListener(type, listener, { capture: true, passive: true });
  }
  return {
    blocked(pointerHeld: boolean): boolean {
      if (pointerHeld) pause();
      return now() < resumeAt;
    },
    dispose() {
      inputTarget.removeEventListener("pointerdown", onInput, { capture: true });
      inputTarget.removeEventListener("beforeinput", pause, { capture: true });
      inputTarget.removeEventListener("compositionupdate", pause, { capture: true });
      for (const [type, listener] of Object.entries(listeners)) {
        viewport.removeEventListener(type, listener, { capture: true });
      }
    },
  };
}

export const FAR_MOUNT_CHUNK = 16;

export function nextMountChunk(
  previous: number,
  frontierAbovePx: number | null,
  near: number,
  reach: number,
  max = FAR_MOUNT_CHUNK,
): number {
  if (frontierAbovePx == null || !(frontierAbovePx > reach)) return near;
  return Math.max(near, Math.min(max, previous * 4));
}

export type AnchorSample = {
  viewportOffset: number;
  scrollTop: number;
  maxScrollTop: number;
};

/** Native scroll anchoring must be off. */
export function anchorCorrection(
  captured: AnchorSample,
  now: AnchorSample,
  minShift = 1,
): number | null {
  // Exact only if the reader did not scroll this frame.
  const clamped = Math.max(0, captured.scrollTop - now.maxScrollTop);
  const shift =
    now.viewportOffset +
    now.scrollTop -
    (captured.viewportOffset + captured.scrollTop) +
    clamped;
  return Math.abs(shift) >= minShift ? shift : null;
}
