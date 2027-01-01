// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { HugeiconsIcon } from "@hugeicons/react";
import { type KeyboardEvent, useId, useLayoutEffect, useRef } from "react";

import { cn } from "@/lib/utils";
import { type AudioIntentId, intentsFor } from "./tools";
import { useEdgeFade } from "./use-edge-fade";

// Story draws its own strip, so the focus an arrow key moves has to outlive this one.
let pendingKeyboardIntent: AudioIntentId | null = null;
let pendingKeyboardTimer: ReturnType<typeof setTimeout> | null = null;

function clearPendingKeyboardIntent() {
  pendingKeyboardIntent = null;
  if (pendingKeyboardTimer !== null) {
    clearTimeout(pendingKeyboardTimer);
    pendingKeyboardTimer = null;
  }
}

export function IntentStrip({
  value,
  label,
  onPick,
  className,
}: {
  value: AudioIntentId;
  label: string;
  onPick: (id: AudioIntentId) => void;
  className?: string;
}) {
  const pillId = useId();
  const scrollRef = useRef<HTMLDivElement>(null);
  const groupRef = useRef<HTMLDivElement>(null);
  const options = intentsFor(value);
  const fade = useEdgeFade(scrollRef, options, { most: 24, sideways: true });

  useLayoutEffect(() => {
    if (pendingKeyboardIntent !== value) return;
    const group = groupRef.current;
    if (!group || group.getClientRects().length === 0) return;
    const activeRadio = group.querySelector<HTMLButtonElement>(
      '[role="radio"][aria-checked="true"]',
    );
    if (!activeRadio) return;
    clearPendingKeyboardIntent();
    activeRadio.focus();
  }, [value]);

  if (!options) return null;

  const activeIndex = Math.max(
    0,
    options.findIndex((option) => option.id === value),
  );

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const rtl =
      groupRef.current !== null &&
      getComputedStyle(groupRef.current).direction === "rtl";
    const last = options.length - 1;
    const next = {
      ArrowRight: activeIndex + (rtl ? -1 : 1),
      ArrowLeft: activeIndex + (rtl ? 1 : -1),
      ArrowDown: activeIndex + 1,
      ArrowUp: activeIndex - 1,
      Home: 0,
      End: last,
    }[event.key];
    if (next === undefined) return;
    event.preventDefault();
    const { id } = options[next < 0 ? last : next > last ? 0 : next];
    if (id === value) return;
    clearPendingKeyboardIntent();
    pendingKeyboardIntent = id;
    pendingKeyboardTimer = setTimeout(clearPendingKeyboardIntent, 150);
    onPick(id);
  };

  return (
    <div
      ref={scrollRef}
      style={fade}
      className={cn(
        "audio-intent-scroll -mx-1 flex w-[calc(100%+0.5rem)] min-w-0 overflow-x-auto px-1 py-0.5 [scrollbar-width:none]!",
        className,
      )}
    >
      <div
        ref={groupRef}
        role="radiogroup"
        aria-label={label}
        onKeyDown={handleKeyDown}
        className="audio-intent-strip isolate mx-auto inline-flex min-h-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center gap-0.5 rounded-full @max-[27rem]/list:min-w-full @max-[27rem]/list:justify-between"
      >
        {options.map((option, index) => {
          const active = index === activeIndex;
          return (
            <button
              key={option.id}
              type="button"
              role="radio"
              aria-checked={active}
              tabIndex={active ? 0 : -1}
              title={option.description}
              onClick={() => onPick(option.id)}
              className={cn(
                "audio-intent-option relative inline-flex min-h-[calc(34px*var(--ui-space-scale,1))] shrink-0 cursor-pointer select-none items-center justify-center gap-1.5 whitespace-nowrap rounded-full py-1 ps-3 pe-3.5 text-ui-13 font-medium tracking-[-0.005em] outline-none transition-[color,background-color,transform] duration-150 ease-out active:scale-[0.97] active:duration-75 [-webkit-tap-highlight-color:transparent] focus-visible:ring-2 focus-visible:ring-ring @max-[27rem]/list:flex-1 @max-[27rem]/list:gap-1 @max-[27rem]/list:px-2 @max-[27rem]/list:text-ui-12p5",
                active ? "text-foreground" : "text-muted-foreground",
              )}
            >
              {active && (
                <SegmentedPill
                  group={`${pillId}-intent`}
                  className="audio-intent-pill"
                />
              )}
              <HugeiconsIcon
                icon={option.icon}
                strokeWidth={1.75}
                aria-hidden="true"
                className={cn(
                  "size-[calc(15px*var(--ui-space-scale,1))] shrink-0 transition-opacity duration-150",
                  active ? "opacity-100" : "opacity-70",
                )}
              />
              <span className="@max-[27rem]/list:hidden">{option.label}</span>
              <span className="@min-[27rem]/list:hidden">
                {option.mobileLabel}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
