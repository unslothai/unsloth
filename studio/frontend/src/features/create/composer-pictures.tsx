// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Add01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useRef } from "react";

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { LibraryItem } from "@/features/library";
import { blobToDataUrl, fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";

import { PictureGrid } from "./picture-thumbs";

export async function readPicture(
  file: File,
  maxSide: number,
): Promise<string | null> {
  if (!file.type.startsWith("image/")) return null;
  try {
    return await fitImageDataUrl(await blobToDataUrl(file), maxSide);
  } catch {
    toast.error("Could not read the image");
    return null;
  }
}

/** The pictures a prompt works from, inside the prompt bar. */
export function ComposerPictures({
  pictures,
  onRemove,
}: {
  /** `badge` names a picture's part; without one, several are numbered. */
  pictures: readonly { src: string; label: string; badge?: string }[];
  onRemove: (index: number) => void;
}) {
  return (
    <ul
      aria-label="Pictures to work from"
      className="flex flex-wrap gap-2 px-1 pb-1"
    >
      {pictures.map(({ src, label, badge }, index) => (
        <li key={label} className="group/source relative">
          <img
            src={src}
            alt={label}
            title={label}
            className="size-14 rounded-xl object-cover ring-1 ring-border/60"
          />
          {(badge || pictures.length > 1) && (
            <span
              aria-hidden="true"
              className="absolute bottom-1 left-1 rounded-md bg-black/60 px-1 text-ui-10 font-medium text-white"
            >
              {badge ?? index + 1}
            </span>
          )}
          <button
            type="button"
            aria-label={`Remove ${label.toLowerCase()}`}
            onClick={() => onRemove(index)}
            className="absolute -right-1.5 -top-1.5 flex size-5 items-center justify-center rounded-full bg-foreground text-background opacity-0 outline-none transition-opacity focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-ring group-hover/source:opacity-100 pointer-coarse:opacity-100"
          >
            <HugeiconsIcon
              icon={Cancel01Icon}
              strokeWidth={2.5}
              className="size-3"
            />
          </button>
        </li>
      ))}
    </ul>
  );
}

export function AddPictureButton({
  active,
  label = "Add a picture",
  title = label,
  kind = "image",
  open,
  onOpenChange: setOpen,
  onFile,
  onItem,
  children,
}: {
  active: boolean;
  label?: string;
  title?: string;
  kind?: "image" | "video";
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onFile?: (file: File) => void;
  onItem: (item: LibraryItem) => void;
  /** More to do with a picture, below the grid; call it to close first. */
  children?: (close: () => void) => ReactNode;
}) {
  const close = () => setOpen(false);
  const button = useRef<HTMLButtonElement>(null);
  return (
    <Popover open={active && open} onOpenChange={setOpen}>
      <Tooltip>
        <TooltipTrigger asChild={true}>
          <PopoverTrigger asChild={true}>
            <Button
              ref={button}
              type="button"
              variant="ghost"
              size="icon-sm"
              aria-label={label}
              className="shrink-0 rounded-full text-muted-foreground hover:bg-accent hover:text-foreground aria-expanded:bg-accent"
            >
              <HugeiconsIcon
                icon={Add01Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
            </Button>
          </PopoverTrigger>
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
      <PopoverContent
        side="top"
        align="start"
        sideOffset={10}
        // Focus on the first tile would open its hint over the title.
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement | null)?.focus();
        }}
        // Words come next, and focus back on the button would open its hint over them.
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          button.current?.closest("form")?.querySelector("textarea")?.focus();
        }}
        className="flex w-80 flex-col gap-3 rounded-3xl p-3 outline-none"
      >
        <p className="px-1 text-ui-13 font-medium">{title}</p>
        <PictureGrid
          active={active && open}
          kind={kind}
          onFile={
            onFile &&
            ((file) => {
              close();
              onFile(file);
            })
          }
          onPick={(item) => {
            close();
            onItem(item);
          }}
        />
        {children?.(close)}
      </PopoverContent>
    </Popover>
  );
}
