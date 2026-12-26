// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon, ImageAdd02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useRef } from "react";

import { Button } from "@/components/ui/button";
import { Popover, PopoverTrigger } from "@/components/ui/popover";
import type { LibraryItem } from "@/features/library";
import { blobToDataUrl, fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { COMPOSER_CHIP, ComposerPopover } from "./composer";
import { PictureGrid } from "./picture-thumbs";

const SLOT = "size-[calc(48px*var(--ui-space-scale,1))] rounded-[14px]";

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

export function ComposerPictures({
  pictures,
  onRemove,
}: {
  /** `badge` names a picture's part; without one, several are numbered. */
  pictures: readonly { src: string; label: string; badge?: string }[];
  onRemove: (index: number) => void;
}) {
  if (pictures.length === 0) return null;
  return (
    <ul
      aria-label="Pictures to work from"
      className="flex flex-wrap gap-2 px-1 pb-1 pt-1.5"
    >
      {pictures.map(({ src, label, badge }, index) => (
        <li key={label} className="group/source create-pop relative">
          <img
            src={src}
            alt={label}
            title={label}
            className={cn("object-cover", SLOT)}
          />
          {(badge || pictures.length > 1) && (
            <span
              aria-hidden="true"
              className="absolute inset-x-0 bottom-0 rounded-b-[14px] bg-gradient-to-t from-black/75 to-transparent pb-0.5 pt-2 text-center text-ui-10 font-medium leading-tight text-white"
            >
              {badge ?? index + 1}
            </span>
          )}
          <button
            type="button"
            aria-label={`Remove ${label.toLowerCase()}`}
            onClick={() => onRemove(index)}
            className="absolute -right-1 -top-1 flex size-4.5 items-center justify-center rounded-full bg-foreground text-background opacity-0 outline-none transition-opacity focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-ring group-hover/source:opacity-100 pointer-coarse:opacity-100"
          >
            <HugeiconsIcon
              icon={Cancel01Icon}
              strokeWidth={2.5}
              className="size-2.5"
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
  icon = ImageAdd02Icon,
  kind = "image",
  open,
  onOpenChange: setOpen,
  onFile,
  onItem,
}: {
  active: boolean;
  label?: string;
  title?: string;
  icon?: IconSvgElement;
  kind?: "image" | "video";
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onFile?: (file: File) => void;
  onItem: (item: LibraryItem) => void;
}) {
  const close = () => setOpen(false);
  const button = useRef<HTMLButtonElement>(null);
  return (
    <Popover open={active && open} onOpenChange={setOpen}>
      <PopoverTrigger asChild={true}>
        <Button
          ref={button}
          type="button"
          variant="ghost"
          aria-label={label}
          className={COMPOSER_CHIP}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
          <span data-chip-name={true}>{label}</span>
        </Button>
      </PopoverTrigger>
      <ComposerPopover
        button={button}
        // Words come next, and focus back on the button would open its hint over them.
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          button.current?.closest("form")?.querySelector("textarea")?.focus();
        }}
        className="w-104 gap-3 outline-none"
      >
        <p className="px-1 text-ui-14 font-medium">{title}</p>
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
      </ComposerPopover>
    </Popover>
  );
}
