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

/** Off-screen spin redraws each frame */
export function SpinnerInView({ className }: { className?: string }) {
  return (
    <span
      ref={watch}
      className={cn(
        "flex items-center justify-center data-out-of-view:[&_*]:animate-none!",
        className,
      )}
    >
      <Spinner className="size-4 text-muted-foreground" />
    </span>
  );
}
