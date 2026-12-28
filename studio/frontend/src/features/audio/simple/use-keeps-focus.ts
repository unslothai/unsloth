// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useEffect } from "react";

/** When the pressed button goes away its box takes focus, or the keyboard restarts at the top. */
export function useKeepsFocus(ref: RefObject<HTMLElement | null>) {
  useEffect(() => {
    const box = ref.current;
    if (!box) return;
    let last: Element | null = null;
    let frame = 0;
    const took = ({ target }: FocusEvent) => {
      last = target as Element;
    };
    const watch = new MutationObserver(() => {
      if (!last || last.isConnected) return;
      last = null;
      frame = requestAnimationFrame(() => {
        if (document.activeElement === document.body)
          box.focus({ preventScroll: true });
      });
    });
    box.addEventListener("focusin", took);
    watch.observe(box, { childList: true, subtree: true });
    return () => {
      box.removeEventListener("focusin", took);
      watch.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [ref]);
}
