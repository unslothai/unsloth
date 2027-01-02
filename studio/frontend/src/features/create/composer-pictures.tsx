// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

import { blobToDataUrl, fitImageDataUrl } from "@/lib/image-fit";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

const SLOT = "size-[calc(48px*var(--ui-space-scale,1))] rounded-md";

export async function readPicture(
  file: File,
  maxSide: number,
): Promise<string | null> {
  if (!file.type.startsWith("image/")) return null;
  try {
    return await fitImageDataUrl(await blobToDataUrl(file), maxSide);
  } catch (error) {
    toast.error("Could not read the image", {
      description: error instanceof Error ? error.message : undefined,
    });
    return null;
  }
}

export function ComposerPictures({
  pictures,
  onRemove,
}: {
  pictures: readonly {
    src: string | null;
    icon?: IconSvgElement;
    label: string;
    badge?: string;
    /** Puts the picture back on the stage. */
    onShow?: () => void;
  }[];
  onRemove: (index: number) => void;
}) {
  if (pictures.length === 0) return null;
  return (
    <ul
      aria-label="Pictures to work from"
      className="flex flex-wrap gap-2 px-1 pb-1 pt-1.5"
    >
      {pictures.map(({ src, icon, label, badge, onShow }, index) => (
        <li key={label} className="group/source create-pop relative">
          {src && onShow ? (
            <button
              type="button"
              aria-label={`Show ${label.toLowerCase()}`}
              title={`Show ${label.toLowerCase()}`}
              onClick={onShow}
              className="block cursor-pointer rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <img src={src} alt="" className={cn("object-cover", SLOT)} />
            </button>
          ) : src ? (
            <img
              src={src}
              alt={label}
              title={label}
              className={cn("object-cover", SLOT)}
            />
          ) : (
            icon && (
              <span
                role="img"
                aria-label={label}
                title={label}
                className={cn(
                  "grid place-items-center bg-wash-8 pb-2 text-muted-foreground",
                  SLOT,
                )}
              >
                <HugeiconsIcon
                  icon={icon}
                  strokeWidth={1.75}
                  className="size-5"
                />
              </span>
            )
          )}
          {(badge || pictures.length > 1) && (
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-0 bottom-0 rounded-b-md bg-gradient-to-t from-black/75 to-transparent pb-0.5 pt-2 text-center text-ui-10 font-medium leading-tight text-white"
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
