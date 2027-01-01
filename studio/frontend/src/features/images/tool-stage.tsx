// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { PlusSignIcon, Tick02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { HTMLAttributes } from "react";

import { cn } from "@/lib/utils";

export interface ExtendSides {
  top: boolean;
  bottom: boolean;
  left: boolean;
  right: boolean;
}

const SIDES = [
  ["top", "left-1/2 -translate-x-1/2 bottom-full mb-2 low:-mb-3.5"],
  ["bottom", "left-1/2 -translate-x-1/2 top-full mt-2 low:-mt-3.5"],
  ["left", "top-1/2 -translate-y-1/2 right-full mr-2 low:-mr-3.5"],
  ["right", "top-1/2 -translate-y-1/2 left-full ml-2 low:-ml-3.5"],
] as const;

export function ExtendPreview({
  src,
  width,
  height,
  sides,
  percent,
  onToggle,
  open,
}: {
  src: string;
  width: number;
  height: number;
  sides: ExtendSides;
  percent: number;
  onToggle: (side: keyof ExtendSides) => void;
  open: HTMLAttributes<HTMLElement>;
}) {
  const by = percent / 100;
  const grown = (on: boolean) => (on ? by : 0);
  const across = 1 + grown(sides.left) + grown(sides.right);
  const down = 1 + grown(sides.top) + grown(sides.bottom);
  const ratio = (width * across) / (height * down);
  return (
    <div className="grid size-full place-items-center [--spare:5rem] [container-type:size] low:[--spare:2rem]">
      <div
        data-testid="images-extend-preview"
        className="relative border border-dashed border-muted-foreground/60 bg-muted/50"
        style={{
          aspectRatio: ratio,
          width: `min(100cqw - var(--spare), (100cqh - var(--spare)) * ${ratio})`,
        }}
      >
        <div
          className="absolute"
          style={{
            left: `${(grown(sides.left) / across) * 100}%`,
            top: `${(grown(sides.top) / down) * 100}%`,
            width: `${100 / across}%`,
            height: `${100 / down}%`,
          }}
        >
          <img
            {...open}
            src={src}
            alt=""
            draggable={false}
            className="size-full cursor-zoom-in object-cover"
          />
        </div>
        {SIDES.map(([side, place]) => (
          <button
            key={side}
            type="button"
            aria-label={`Extend the ${side}`}
            aria-pressed={sides[side]}
            title={
              sides[side] ? `Do not extend the ${side}` : `Extend the ${side}`
            }
            onClick={() => onToggle(side)}
            className={cn(
              "absolute z-10 flex size-7 items-center justify-center rounded-full shadow-md outline-none ring-1 ring-border transition-colors focus-visible:ring-2 focus-visible:ring-ring",
              place,
              sides[side]
                ? "bg-foreground text-background"
                : "bg-card text-muted-foreground hover:text-foreground",
            )}
          >
            <HugeiconsIcon
              icon={sides[side] ? Tick02Icon : PlusSignIcon}
              strokeWidth={2}
              className="size-3.5"
            />
          </button>
        ))}
      </div>
    </div>
  );
}
