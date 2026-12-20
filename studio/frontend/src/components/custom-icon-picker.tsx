// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SegmentedPill } from "@/components/segmented-control";
import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  CUSTOM_ICON_SHAPE_CLASS,
  type ProviderIconShape,
  providerIconFromFile,
} from "@/features/chat/stores/provider-icons-store";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import {
  Edit03Icon,
  ImageIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useId, useRef } from "react";
import { toast } from "sonner";

const SHAPES: { value: ProviderIconShape; label: string }[] = [
  { value: "circle", label: "Circle" },
  { value: "rounded", label: "Rounded" },
  { value: "none", label: "None" },
];

/** Profile-picture style: click to upload, the pencil sets the shape or removes the upload. */
export function CustomIconPicker({
  src,
  shape,
  onSrc,
  onShape,
  fallback,
  label,
  className = "size-10",
  fallbackClassName = "rounded-full",
}: {
  src: string | null;
  shape: ProviderIconShape;
  onSrc: (src: string | null) => void;
  onShape: (shape: ProviderIconShape) => void;
  /** Shown while nothing is uploaded. */
  fallback: ReactNode;
  label: string;
  className?: string;
  fallbackClassName?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const pillId = useId();
  return (
    <div className="relative shrink-0">
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="sr-only"
        tabIndex={-1}
        aria-hidden={true}
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (!file) return;
          providerIconFromFile(file).then(onSrc, (error: unknown) =>
            toast.error(
              error instanceof Error
                ? error.message
                : "That image could not be read.",
            ),
          );
        }}
      />
      <button
        type="button"
        data-custom-icon-picker=""
        aria-label={label}
        onClick={() => inputRef.current?.click()}
        className={cn(
          "group relative grid place-items-center overflow-hidden focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
          className,
          src
            ? shape === "rounded"
              ? "rounded-[22%]"
              : shape === "none"
                ? "rounded-none"
                : "rounded-full"
            : fallbackClassName,
        )}
      >
        {src ? (
          <img
            src={src}
            alt=""
            className={cn("size-full", CUSTOM_ICON_SHAPE_CLASS[shape])}
          />
        ) : (
          fallback
        )}
        <span className="absolute inset-0 grid place-items-center rounded-[inherit] bg-black/45 opacity-0 transition-opacity group-hover:opacity-100 any-pointer-coarse:opacity-100">
          <HugeiconsIcon
            icon={ImageIcon}
            className="size-4 text-white"
            strokeWidth={2}
          />
        </span>
      </button>
      <Popover>
        <PopoverTrigger asChild={true}>
          <button
            type="button"
            aria-label="Icon options"
            title="Icon options"
            className="absolute top-[85.36%] left-[85.36%] flex size-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-border bg-background text-foreground shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] transition-colors hover:bg-muted focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]"
          >
            <HugeiconsIcon
              icon={Edit03Icon}
              className="size-2.5"
              strokeWidth={2}
            />
          </button>
        </PopoverTrigger>
        <PopoverContent
          align="start"
          sideOffset={10}
          className="w-auto gap-4 p-4"
        >
          <div className="flex items-center justify-between gap-3">
            <span className="whitespace-nowrap text-ui-11 font-medium uppercase tracking-wide text-muted-foreground">
              Icon shape
            </span>
            <div className="hub-tab-toggle flex h-8 shrink-0 items-center rounded-full">
              {SHAPES.map((option) => (
                <button
                  key={option.value}
                  type="button"
                  onClick={() => onShape(option.value)}
                  aria-pressed={shape === option.value}
                  className={cn(
                    "relative inline-flex h-8 items-center justify-center rounded-full px-3.5 text-ui-13 font-medium transition-colors",
                    shape === option.value
                      ? "text-foreground"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  {shape === option.value && (
                    <SegmentedPill group={`${pillId}-icon-shape`} />
                  )}
                  {option.label}
                </button>
              ))}
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button
              type="button"
              variant="outline"
              onClick={() => inputRef.current?.click()}
              className="w-fit gap-2 rounded-full text-sm"
            >
              <HugeiconsIcon
                icon={Upload01Icon}
                className="size-4"
                strokeWidth={2}
              />
              Upload image
            </Button>
            <Button
              type="button"
              variant="ghost"
              onClick={() => onSrc(null)}
              disabled={src === null}
              aria-label="Use the default icon"
              title="Use the default icon"
              className="size-9 shrink-0 rounded-full p-0 text-muted-foreground"
            >
              <HugeiconsIcon
                icon={TrashIcon}
                className="size-4"
                strokeWidth={2}
              />
            </Button>
          </div>
        </PopoverContent>
      </Popover>
    </div>
  );
}
