// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { markComposerScrollEdges } from "@/lib/composer-scroll-fade";
import { type RefObject, useEffect } from "react";

/** For a prompt box outside chat, with the `composer-text-fade` class. */
export function useComposerTextFade(
  box: RefObject<HTMLElement | null>,
  text: string,
): void {
  // biome-ignore lint/correctness/useExhaustiveDependencies: other text, other height
  useEffect(() => {
    const field = box.current?.matches("textarea")
      ? box.current
      : box.current?.querySelector("textarea");
    if (!field) {
      return;
    }
    const mark = () => markComposerScrollEdges(field as HTMLTextAreaElement);
    // Reports once on observe, so new text is marked too.
    const observer = new ResizeObserver(mark);
    observer.observe(field);
    field.addEventListener("scroll", mark, { passive: true });
    return () => {
      observer.disconnect();
      field.removeEventListener("scroll", mark);
    };
  }, [box, text]);
}
