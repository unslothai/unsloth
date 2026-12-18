// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isFollowingTail } from "@/components/tauri/log-follow";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";

import { HugeiconsIcon } from "@hugeicons/react";
import { useLayoutEffect, useRef } from "react";

/** Shared log tail; scrolling up pins the view, scrolling back to the bottom resumes follow. */
export function LogDetails({
  showLabel,
  hideLabel,
  lines,
}: {
  showLabel: string;
  hideLabel: string;
  lines: string[];
}) {
  const detailsRef = useRef<HTMLDetailsElement>(null);
  const logRef = useRef<HTMLPreElement>(null);
  // A ref: re-rendering per scroll event while a log streams is too costly.
  const following = useRef(true);

  const text = lines.join("\n");

  // Layout effect so new lines never paint at the old offset first.
  // biome-ignore lint/correctness/useExhaustiveDependencies: text is the trigger, not a read - new lines changed the DOM, which is what there is to react to
  useLayoutEffect(() => {
    if (!following.current) {
      return;
    }
    const log = logRef.current;
    if (!log) {
      return;
    }
    log.scrollTop = log.scrollHeight;
  }, [text]);

  function handleScroll() {
    const log = logRef.current;
    if (!log) {
      return;
    }
    following.current = isFollowingTail(log);
  }

  function handleToggle() {
    // Closed <details> has no layout, so scrollTop cannot be set while hidden; catch up on open.
    if (!detailsRef.current?.open) {
      return;
    }
    following.current = true;
    const log = logRef.current;
    if (log) {
      log.scrollTop = log.scrollHeight;
    }
  }

  if (lines.length === 0) {
    return null;
  }

  return (
    <details
      ref={detailsRef}
      onToggle={handleToggle}
      className="log-details group mt-2 w-full max-w-sm text-left"
    >
      <summary className="mx-auto flex w-fit cursor-pointer list-none items-center gap-1 rounded-full py-1 pr-1.5 pl-2.5 text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring [&::-webkit-details-marker]:hidden">
        <span className="group-open:hidden">{showLabel}</span>
        <span className="hidden group-open:inline">{hideLabel}</span>
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          aria-hidden="true"
          strokeWidth={1.5}
          className="size-[calc(13px*var(--ui-space-scale,1))] shrink-0 transition-transform duration-200 group-open:rotate-90 motion-reduce:transition-none"
        />
      </summary>
      {/* The frame clips; the log scrolls inside it, so the thumb sits inset from the border and corners. */}
      <div className="mt-2.5 overflow-hidden rounded-xl border border-border/40 bg-muted/40">
        <pre
          ref={logRef}
          onScroll={handleScroll}
          className="log-details-log max-h-36 overflow-auto whitespace-pre-wrap break-words py-3 pr-1.5 pl-3.5 font-mono text-ui-10 leading-relaxed text-muted-foreground"
        >
          {text}
        </pre>
      </div>
    </details>
  );
}
