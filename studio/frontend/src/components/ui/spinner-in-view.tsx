// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import { Spinner } from "./spinner";

let observer: IntersectionObserver | undefined;

function watch(el: HTMLElement | null) {
  if (!el || typeof IntersectionObserver === "undefined") return;
  observer ??= new IntersectionObserver((entries) => {
    for (const { target, isIntersecting } of entries) {
      target.toggleAttribute("data-out-of-view", !isIntersecting);
    }
  });
  const shared = observer;
  shared.observe(el);
  return () => shared.unobserve(el);
}

/** Rests while scrolled out of view: a spinner turning off screen redraws the window on every frame.
 *  Not content-visibility: Chromium still runs what lies within 1.5 windows of the edge. */
export function SpinnerInView({ className }: { className?: string }) {
  return (
    <span
      ref={watch}
      className={cn(
        // Every descendant, and important: Linux desktop turns the svg's children, by a stronger rule.
        "flex items-center justify-center data-out-of-view:[&_*]:animate-none!",
        className,
      )}
    >
      <Spinner className="size-4 text-muted-foreground" />
    </span>
  );
}
