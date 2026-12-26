// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ImageAdd01Icon,
  PlusSignIcon,
  Tick02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";

import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

import { WORKFLOW_TABS, type WorkflowId } from "./workflows";

const START: Record<Exclude<WorkflowId, "create">, string> = {
  edit: "Pick a picture to edit",
  transform: "Pick a picture to redraw",
  inpaint: "Pick a picture to paint on",
  extend: "Pick a picture to extend",
  upscale: "Pick a picture to enlarge",
  reference: "Pick a picture to go by",
};

/** A tool with nothing to work on yet. */
export function ToolStart({
  workflow,
  hasPictures,
  onFile,
}: {
  workflow: Exclude<WorkflowId, "create">;
  hasPictures: boolean;
  onFile: (file: File) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const tab = WORKFLOW_TABS.find(({ id }) => id === workflow);
  return (
    <div className="flex max-w-sm flex-col items-center gap-3 text-center">
      {tab && (
        <HugeiconsIcon
          icon={tab.icon}
          strokeWidth={1.5}
          className="size-10 text-muted-foreground"
        />
      )}
      <h2 className="font-heading text-xl font-medium">{START[workflow]}</h2>
      <p className="text-balance text-sm text-muted-foreground">
        {tab?.hint}.{" "}
        {hasPictures
          ? "Choose one of yours on the right, or drop one here."
          : "Drop one here, or upload it."}
      </p>
      <input
        ref={input}
        type="file"
        accept="image/*"
        aria-label="Upload a picture to work on"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) onFile(file);
        }}
      />
      <Button
        type="button"
        variant="secondary"
        className="mt-1 gap-2 rounded-full"
        onClick={() => input.current?.click()}
      >
        <HugeiconsIcon
          icon={ImageAdd01Icon}
          strokeWidth={1.75}
          className="size-4"
        />
        Upload a picture
      </Button>
    </div>
  );
}

export interface ExtendSides {
  top: boolean;
  bottom: boolean;
  left: boolean;
  right: boolean;
}

const SIDES = [
  ["top", "left-1/2 -translate-x-1/2 bottom-full mb-2"],
  ["bottom", "left-1/2 -translate-x-1/2 top-full mt-2"],
  ["left", "top-1/2 -translate-y-1/2 right-full mr-2"],
  ["right", "top-1/2 -translate-y-1/2 left-full ml-2"],
] as const;

/** The picture inside the canvas it will grow to; each side switches on and off right there. */
export function ExtendPreview({
  src,
  width,
  height,
  sides,
  percent,
  onToggle,
}: {
  src: string;
  width: number;
  height: number;
  sides: ExtendSides;
  percent: number;
  onToggle: (side: keyof ExtendSides) => void;
}) {
  const by = percent / 100;
  const grown = (on: boolean) => (on ? by : 0);
  const across = 1 + grown(sides.left) + grown(sides.right);
  const down = 1 + grown(sides.top) + grown(sides.bottom);
  const ratio = (width * across) / (height * down);
  return (
    <div className="grid size-full place-items-center [container-type:size]">
      <div
        data-testid="images-extend-preview"
        className="relative rounded-2xl border border-dashed border-muted-foreground/60 bg-muted/50"
        style={{
          aspectRatio: ratio,
          width: `min(100cqw - 5rem, (100cqh - 5rem) * ${ratio})`,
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
            src={src}
            alt=""
            draggable={false}
            className="size-full rounded-lg object-cover"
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
