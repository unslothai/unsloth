// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect } from "react";
import { filePlace, keepFilePlace } from "./file-places";

const REST_MS = 250;
// Long Markdown is drawn a part at a time, so its height is not known at once.
const SETTLE_MS = 1500;

const scrollerIn = (root: Element) =>
  [...root.querySelectorAll<HTMLElement>(".overflow-auto")].find((element) => element.scrollHeight > element.clientHeight + 1);

/** Opens text where it was left, by share of its height: zoom and wrapping change the pixels. */
export function useTextPlace(root: HTMLElement | null, key: string | undefined, lasting: boolean): void {
  useEffect(() => {
    if (!root || !key) return;
    const share = filePlace(key)?.share ?? 0;
    const started = performance.now();
    let frame = 0;
    const settle = () => {
      const scroller = scrollerIn(root);
      if (scroller) {
        const top = share * scroller.scrollHeight;
        if (Math.abs(scroller.scrollTop - top) > 1) scroller.scrollTop = top;
      }
      frame = performance.now() - started < SETTLE_MS ? requestAnimationFrame(settle) : 0;
    };
    if (share > 0) frame = requestAnimationFrame(settle);
    const stop = () => {
      cancelAnimationFrame(frame);
      frame = 0;
    };
    let timer = 0;
    let latest: HTMLElement | null = null;
    const tell = () => {
      timer = 0;
      if (latest && latest.scrollHeight > latest.clientHeight) keepFilePlace(key, { share: latest.scrollTop / latest.scrollHeight }, lasting);
    };
    const onScroll = (event: Event) => {
      if (frame || !(event.target instanceof HTMLElement) || event.target.scrollHeight <= event.target.clientHeight + 1) return;
      latest = event.target;
      window.clearTimeout(timer);
      timer = window.setTimeout(tell, REST_MS);
    };
    const inputs = ["wheel", "pointerdown", "keydown", "touchstart"] as const;
    for (const input of inputs) root.addEventListener(input, stop, { capture: true, passive: true });
    root.addEventListener("scroll", onScroll, { capture: true, passive: true });
    return () => {
      stop();
      for (const input of inputs) root.removeEventListener(input, stop, { capture: true });
      root.removeEventListener("scroll", onScroll, { capture: true });
      window.clearTimeout(timer);
      if (timer) tell();
    };
  }, [root, key, lasting]);
}
