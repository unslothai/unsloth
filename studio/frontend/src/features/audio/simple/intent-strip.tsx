// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type KeyboardEvent,
  type RefObject,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

import { cn } from "@/lib/utils";
import { type AudioIntentId, intentsFor } from "./tools";

function useHorizontalFade(
  box: RefObject<HTMLElement | null>,
  content: unknown,
  most = 24,
): { maskImage?: string } {
  const [{ left, right }, setEdges] = useState({ left: 0, right: 0 });
  // biome-ignore lint/correctness/useExhaustiveDependencies: recompute when options change
  useLayoutEffect(() => {
    const element = box.current;
    if (!element) return;
    const read = () => {
      const max = Math.max(0, element.scrollWidth - element.clientWidth);
      if (max <= 2) {
        setEdges((now) =>
          now.left === 0 && now.right === 0 ? now : { left: 0, right: 0 },
        );
        return;
      }
      const rtl =
        typeof getComputedStyle === "function" &&
        getComputedStyle(element).direction === "rtl";
      const offset = Math.min(max, Math.abs(element.scrollLeft));
      const hidden = (px: number) =>
        px > 2 ? Math.min(Math.round(px), most) : 0;
      const nextLeft = hidden(rtl ? max - offset : offset);
      const nextRight = hidden(rtl ? offset : max - offset);
      setEdges((now) =>
        now.left === nextLeft && now.right === nextRight
          ? now
          : { left: nextLeft, right: nextRight },
      );
    };
    read();
    const observer =
      typeof ResizeObserver === "function" ? new ResizeObserver(read) : null;
    observer?.observe(element);
    for (const child of element.children) observer?.observe(child);
    element.addEventListener("scroll", read, { passive: true });
    return () => {
      observer?.disconnect();
      element.removeEventListener("scroll", read);
    };
  }, [box, content, most]);
  if (!(left || right)) return {};
  return {
    maskImage: `linear-gradient(to right, ${left ? `transparent, black ${left}px` : "black"}, ${right ? `black calc(100% - ${right}px), transparent` : "black"})`,
  };
}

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
  const fade = useHorizontalFade(scrollRef, options);

  useLayoutEffect(() => {
    if (pendingKeyboardIntent !== value) return;
    const group = groupRef.current;
    if (!group) return;
    if (
      typeof group.getClientRects === "function" &&
      group.getClientRects().length === 0
    ) {
      return;
    }
    const activeRadio = group.querySelector<HTMLButtonElement>(
      '[role="radio"][aria-checked="true"]',
    );
    if (!activeRadio) return;
    clearPendingKeyboardIntent();
    activeRadio.focus();
  }, [value]);

  if (!options || options.length < 2) return null;

  const activeIndex = Math.max(
    0,
    options.findIndex((option) => option.id === value),
  );

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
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
    if (target.id !== value) {
      clearPendingKeyboardIntent();
      pendingKeyboardIntent = target.id;
      pendingKeyboardTimer = setTimeout(clearPendingKeyboardIntent, 150);
      onPick(target.id);
      return;
    }
    const radios = groupRef.current?.querySelectorAll<HTMLButtonElement>(
      '[role="radio"]',
    );
    radios?.[nextIndex]?.focus();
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
