// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useRef, useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { cn } from "@/lib/utils";

/** Output size controls shared by the Images and Video Create panels. */

// Landscape ratios; portrait mirrors them.
export const ASPECT_RATIOS: Record<string, [number, number]> = {
  "1:1": [1, 1],
  "3:2": [3, 2],
  "4:3": [4, 3],
  "16:9": [16, 9],
  "21:9": [21, 9],
};

// The ratio key is compared long:short, so it survives orientation.
export function matchAspect(
  width: number,
  height: number,
): { key: string; portrait: boolean } {
  const target = Math.max(width, height) / Math.min(width, height);
  const found = Object.entries(ASPECT_RATIOS).find(
    ([, [a, b]]) => Math.abs(target - a / b) < 0.01,
  );
  return { key: found ? found[0] : "custom", portrait: height > width };
}

/** A width or height box: type a value, or pick one of `options` from the chevron menu. */
export function DimensionSelect({
  icon,
  label,
  value,
  active,
  onChange,
  options,
  snap,
}: {
  icon: IconSvgElement;
  label: string;
  value: number;
  /** Off while its page is hidden, which would leave the menu over another one. */
  active: boolean;
  onChange: (value: number) => void;
  options: number[];
  snap: (value: number) => number;
}) {
  // Its own, never the page's: the panel and the prompt bar both show these boxes, and a menu opened by the hidden
  // one lands in the screen's corner and closes the popover.
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const chevron = useRef<HTMLButtonElement>(null);
  // The menu hangs from the whole box, though only its chevron opens it.
  const [place, setPlace] = useState({ width: 0, below: 0, beside: 0 });
  const changeOpen = (next: boolean) => {
    const whole = box.current?.getBoundingClientRect();
    const own = chevron.current?.getBoundingClientRect();
    if (next && whole && own)
      setPlace({
        width: whole.width,
        below: whole.bottom - own.bottom + 6,
        beside: own.right - whole.right,
      });
    setOpen(next);
  };
  // Typing is held in a draft so a half-entered number is not snapped mid-keystroke.
  const [draft, setDraft] = useState(String(value));
  const [lastValue, setLastValue] = useState(value);
  if (value !== lastValue) {
    setLastValue(value);
    setDraft(String(value));
  }
  const commit = () => {
    const typed = Number(draft);
    const next = snap(Number.isFinite(typed) && typed > 0 ? typed : value);
    setDraft(String(next));
    setLastValue(next);
    if (next !== value) onChange(next);
  };
  const pick = (n: number) => {
    setDraft(String(n));
    setLastValue(n);
    onChange(n);
  };
  return (
    <div
      ref={box}
      className="flex h-9 flex-1 items-center gap-2 rounded-full border border-border bg-background px-3.5 transition-colors focus-within:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-within:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]"
    >
      <HugeiconsIcon
        icon={icon}
        strokeWidth={1.75}
        className="size-4 shrink-0 text-muted-foreground"
      />
      <input
        aria-label={label}
        inputMode="numeric"
        value={draft}
        onChange={(e) => setDraft(e.target.value.replace(/[^0-9]/g, ""))}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            commit();
          }
        }}
        className="w-full min-w-0 bg-transparent text-sm tabular-nums outline-none"
      />
      <DropdownMenu open={active && open} onOpenChange={changeOpen}>
        <DropdownMenuTrigger
          ref={chevron}
          aria-label={`${label} presets`}
          className="-mr-1 shrink-0 cursor-pointer rounded-full p-1 text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className={cn("size-4 transition-transform", open && "rotate-180")}
          />
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          sideOffset={place.below}
          alignOffset={place.beside}
          style={{ width: place.width }}
          className="create-menu create-menu-long !m-0 min-w-32 max-h-[min(--spacing(72),var(--radix-dropdown-menu-content-available-height))]"
        >
          <DropdownMenuRadioGroup
            // Opens on the size in use, not at the far end of the list; a frame on, once the menu has its height.
            ref={(list) => {
              if (list)
                requestAnimationFrame(() =>
                  list
                    .querySelector("[data-state=checked]")
                    ?.scrollIntoView({ block: "center" }),
                );
            }}
            value={String(value)}
            onValueChange={(next) => pick(Number(next))}
          >
            {options.map((n) => (
              <DropdownMenuRadioItem key={n} value={String(n)}>
                <span className="tabular-nums">{n}</span>
              </DropdownMenuRadioItem>
            ))}
          </DropdownMenuRadioGroup>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
