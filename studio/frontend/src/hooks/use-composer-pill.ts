// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { prefersReducedMotion } from "@/features/settings/stores/appearance-custom-store";
import {
  type RefObject,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

function inputWraps(el: HTMLTextAreaElement, height: number): boolean {
  const style = getComputedStyle(el);
  const px = (value: string) => Number.parseFloat(value) || 0;
  const lines = height - px(style.paddingTop) - px(style.paddingBottom);
  return lines > (px(style.lineHeight) || 24) * 1.5;
}

/**
 * The composer as one row until the draft needs more. Latched until the draft is cleared, or it
 * would flip at the wrap boundary: the two-row input is wider, so the same text fits it again.
 */
export function useComposerPill({
  enabled,
  empty,
  height,
  needsRoom,
  inputRef,
  editorRef,
}: {
  enabled: boolean;
  empty: boolean;
  /** Autosize's last height, so a change re-checks the draft. */
  height: number;
  needsRoom: boolean;
  inputRef: RefObject<HTMLTextAreaElement | null>;
  editorRef: RefObject<HTMLElement | null>;
}): boolean {
  const [wrapped, setWrapped] = useState(false);
  const pill = enabled && !wrapped && !needsRoom;

  // Before paint, so a second line never shows inside the single row. Read off the input, which
  // autosize has just sized: `height` can still be a wrapped placeholder's, and scrollHeight lags
  // while the frame eases down.
  // biome-ignore lint/correctness/useExhaustiveDependencies: height is the trigger.
  useLayoutEffect(() => {
    const el = inputRef.current;
    if (empty) setWrapped(false);
    else if (
      pill &&
      el &&
      inputWraps(el, Number.parseFloat(el.style.height) || 0)
    )
      setWrapped(true);
  }, [empty, pill, height, inputRef]);

  // A side panel or a longer model name can narrow the row under a draft that used to fit.
  useEffect(() => {
    const editor = editorRef.current;
    if (!(pill && editor)) return;
    let width = editor.clientWidth;
    const observer = new ResizeObserver(() => {
      if (editor.clientWidth === width) return;
      width = editor.clientWidth;
      const el = inputRef.current;
      if (el?.value && inputWraps(el, el.scrollHeight)) setWrapped(true);
    });
    observer.observe(editor);
    return () => observer.disconnect();
  }, [pill, editorRef, inputRef]);

  // Autosize needs the new width at once, so the text's position is eased instead.
  const wasPill = useRef(pill);
  useLayoutEffect(() => {
    const changed = wasPill.current !== pill;
    wasPill.current = pill;
    const editor = editorRef.current;
    const line = editor?.parentElement;
    if (!(enabled && changed && editor && line) || prefersReducedMotion())
      return;
    const lead =
      line.querySelector<HTMLElement>(".unsloth-composer-left")?.offsetWidth ??
      0;
    const toward = getComputedStyle(line).direction === "rtl" ? -1 : 1;
    editor.animate(
      [
        { transform: `translateX(${(pill ? -lead : lead) * toward}px)` },
        { transform: "none" },
      ],
      { duration: 280, easing: "cubic-bezier(0.22, 1, 0.36, 1)" },
    );
  }, [enabled, pill, editorRef]);

  return pill;
}
