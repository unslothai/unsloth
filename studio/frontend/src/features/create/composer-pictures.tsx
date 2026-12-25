// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Add01Icon, Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useRef } from "react";

import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { blobToDataUrl, fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";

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
  pictures: readonly { src: string; label: string }[];
  onRemove: (index: number) => void;
}) {
  return (
    <ul
      aria-label="Pictures to work from"
      className="flex flex-wrap gap-2 px-1 pb-1"
    >
      {pictures.map(({ src, label }, index) => (
        <li key={label} className="group/source relative">
          <img
            src={src}
            alt={label}
            title={label}
            className="size-14 rounded-xl object-cover ring-1 ring-border/60"
          />
          {pictures.length > 1 && (
            <span
              aria-hidden="true"
              className="absolute bottom-1 left-1 rounded-md bg-black/60 px-1 text-ui-10 font-medium text-white"
            >
              {index + 1}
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
  label = "Add a picture",
  disabled,
  onFile,
}: {
  label?: string;
  disabled?: boolean;
  onFile: (file: File) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input
        ref={input}
        type="file"
        accept="image/*"
        aria-label={label}
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) onFile(file);
        }}
      />
      <Tooltip>
        <TooltipTrigger asChild={true}>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={label}
            disabled={disabled}
            onClick={() => input.current?.click()}
            className="shrink-0 rounded-full text-muted-foreground hover:bg-accent hover:text-foreground"
          >
            <HugeiconsIcon
              icon={Add01Icon}
              strokeWidth={1.75}
              className="size-icon"
            />
          </Button>
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    </>
  );
}
