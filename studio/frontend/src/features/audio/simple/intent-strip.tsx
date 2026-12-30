// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { HugeiconsIcon } from "@hugeicons/react";
import { type KeyboardEvent, useId, useRef } from "react";

import { cn } from "@/lib/utils";
import { type AudioIntentId, intentsFor } from "./tools";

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
  const groupRef = useRef<HTMLDivElement>(null);
  const options = intentsFor(value);
  if (!options || options.length < 2) return null;

  const activeIndex = Math.max(
    0,
    options.findIndex((option) => option.id === value),
  );

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const rtl =
      typeof getComputedStyle === "function" &&
      groupRef.current !== null &&
      getComputedStyle(groupRef.current).direction === "rtl";
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") {
      const step = event.key === "ArrowRight" && rtl ? -1 : 1;
      nextIndex = (activeIndex + step + options.length) % options.length;
    } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
      const step = event.key === "ArrowLeft" && rtl ? 1 : -1;
      nextIndex = (activeIndex + step + options.length) % options.length;
    } else if (event.key === "Home") {
      nextIndex = 0;
    } else if (event.key === "End") {
      nextIndex = options.length - 1;
    }
    if (nextIndex === null) return;
    event.preventDefault();
    const target = options[nextIndex];
    if (!target) return;
    if (target.id !== value) onPick(target.id);
    const radios = groupRef.current?.querySelectorAll<HTMLButtonElement>(
      '[role="radio"]',
    );
    radios?.[nextIndex]?.focus();
  };

  return (
    <div
      className={cn(
        "-mx-1 flex w-[calc(100%+0.5rem)] overflow-x-auto px-1 py-0.5 [scrollbar-width:none]",
        className,
      )}
    >
      <div
        ref={groupRef}
        role="radiogroup"
        aria-label={label}
        onKeyDown={handleKeyDown}
        className="audio-intent-strip isolate mx-auto inline-flex h-[calc(34px*var(--ui-space-scale,1))] shrink-0 items-center gap-0.5 rounded-full @max-[27rem]/list:w-full @max-[27rem]/list:justify-between"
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
                "audio-intent-option relative inline-flex h-full shrink-0 cursor-pointer select-none items-center justify-center gap-1.5 whitespace-nowrap rounded-full ps-3 pe-3.5 text-ui-13 font-medium tracking-[-0.005em] outline-none transition-[color,background-color,transform] duration-150 ease-out active:scale-[0.97] active:duration-75 [-webkit-tap-highlight-color:transparent] focus-visible:ring-2 focus-visible:ring-ring @max-[27rem]/list:flex-1 @max-[27rem]/list:gap-1 @max-[27rem]/list:px-2 @max-[27rem]/list:text-ui-12p5",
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
                  "size-[15px] shrink-0 transition-opacity duration-150",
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
