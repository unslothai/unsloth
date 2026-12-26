// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ImageAdd02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { LibraryItem } from "@/features/library";
import { useLibraryThumbnail } from "@/features/library/hooks";
import { useLibraryStore } from "@/features/library/store";
import { cn } from "@/lib/utils";

import { usePictures } from "./use-wall-stacks";
import { wallName } from "./wall-items";

/** Loads the thumbnail once what holds it is near the screen. */
export function useNearThumbnail<T extends HTMLElement>(item: LibraryItem) {
  const ref = useRef<T>(null);
  const [near, setNear] = useState(false);
  const { url } = useLibraryThumbnail(item, near);
  useEffect(() => {
    const node = ref.current;
    if (!node || near) return;
    const observer = new IntersectionObserver(
      (entries) => entries.some((e) => e.isIntersecting) && setNear(true),
      { rootMargin: "200px" },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [near]);
  return { ref, url };
}

function Thumb({
  item,
  current,
  className,
  onPick,
}: {
  item: LibraryItem;
  current?: boolean;
  className?: string;
  onPick: (item: LibraryItem) => void;
}) {
  const { ref, url } = useNearThumbnail<HTMLButtonElement>(item);
  return (
    <button
      ref={ref}
      type="button"
      aria-label={wallName(item) || item.name}
      aria-pressed={current}
      title={wallName(item)}
      onClick={() => onPick(item)}
      className={cn(
        "relative aspect-square shrink-0 overflow-hidden rounded-lg bg-muted outline-none transition-opacity focus-visible:ring-2 focus-visible:ring-ring",
        current
          ? "ring-2 ring-foreground ring-offset-2 ring-offset-card"
          : "opacity-75 hover:opacity-100 focus-visible:opacity-100",
        className,
      )}
    >
      {url && (
        <img
          src={url}
          alt=""
          draggable={false}
          className="size-full object-cover"
        />
      )}
    </button>
  );
}

function UploadTile({
  onFile,
  className,
}: { onFile: (file: File) => void; className?: string }) {
  const input = useRef<HTMLInputElement>(null);
  return (
    <>
      <input
        ref={input}
        type="file"
        accept="image/*"
        aria-label="Upload a picture"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) onFile(file);
        }}
      />
      <Tooltip>
        <TooltipTrigger asChild={true}>
          <button
            type="button"
            aria-label="Upload a picture"
            onClick={() => input.current?.click()}
            className={cn(
              "flex aspect-square shrink-0 items-center justify-center rounded-lg bg-wash-8 text-muted-foreground outline-none transition-colors hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
              className,
            )}
          >
            <HugeiconsIcon
              icon={ImageAdd02Icon}
              strokeWidth={1.75}
              className="size-5"
            />
          </button>
        </TooltipTrigger>
        <TooltipContent>Upload a picture</TooltipContent>
      </Tooltip>
    </>
  );
}

const PAGE = 30;

/** Upload, or pick one already made. */
export function PictureGrid({
  active,
  kind,
  onFile,
  onPick,
}: {
  active: boolean;
  kind: "image" | "video";
  /** Off for clips, which come from the gallery. */
  onFile?: (file: File) => void;
  onPick: (item: LibraryItem) => void;
}) {
  const stacks = usePictures(active, kind);
  const [shown, setShown] = useState(PAGE);
  if (!onFile && stacks.length === 0)
    return (
      <p className="px-1 pb-1 text-ui-13 text-muted-foreground">
        No clips yet. Make one first, then continue it from here.
      </p>
    );
  return (
    <div
      className="hover-scrollbar grid max-h-72 grid-cols-4 gap-2 overflow-y-auto p-0.5"
      onScroll={({ currentTarget: el }) =>
        el.scrollHeight - el.scrollTop - el.clientHeight < 200 &&
        shown < stacks.length &&
        setShown(shown + PAGE)
      }
    >
      {onFile && <UploadTile onFile={onFile} />}
      {stacks.slice(0, shown).map(({ item }) => (
        <Thumb key={item.id} item={item} onPick={onPick} />
      ))}
    </div>
  );
}

/** Beside the picture a tool works on: every version of it, and the others to switch to. */
export function PictureStrip({
  active,
  current,
  onFile,
  onPick,
}: {
  active: boolean;
  current: string | null;
  onFile: (file: File) => void;
  onPick: (item: LibraryItem) => void;
}) {
  const stacks = usePictures(active);
  const ref = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(PAGE);
  const at = stacks.findIndex(({ versions }) =>
    versions.some(({ id }) => id === current),
  );
  const refresh = useLibraryStore((s) => s.refresh);
  // A result that has just finished on the stage.
  const unlisted = active && current !== null && at < 0;
  useEffect(() => {
    if (unlisted) void refresh();
  }, [unlisted, refresh]);
  useEffect(() => {
    if (active && current)
      ref.current
        ?.querySelector("[aria-pressed=true]")
        ?.scrollIntoView({ block: "nearest" });
  }, [active, current]);
  if (stacks.length === 0) return null;
  return (
    <div className="pointer-events-none absolute top-(--create-top) bottom-0 right-(--create-edge) z-20 hidden items-center py-2 @[44rem]:flex">
      <div
        ref={ref}
        role="toolbar"
        aria-orientation="vertical"
        aria-label="Pictures"
        onScroll={({ currentTarget: el }) =>
          el.scrollHeight - el.scrollTop - el.clientHeight < 200 &&
          shown < stacks.length &&
          setShown(shown + PAGE)
        }
        className="pointer-events-auto flex max-h-[min(100%,calc(600px*var(--ui-space-scale,1)))] w-[calc(68px*var(--ui-space-scale,1))] flex-col gap-2 overflow-y-auto rounded-3xl bg-card p-2 shadow-[var(--composer-shadow)] [scrollbar-width:none]!"
      >
        <UploadTile onFile={onFile} />
        {stacks
          .slice(0, Math.max(shown, at + 1))
          .map(({ item, versions }, index) =>
            index === at && versions.length > 1 ? (
              <fieldset
                key={item.id}
                aria-label="Versions of this picture"
                className="-mx-1 grid min-w-0 gap-2 rounded-xl bg-muted p-1"
              >
                {versions.map((version) => (
                  <Thumb
                    key={version.id}
                    item={version}
                    current={version.id === current}
                    onPick={onPick}
                  />
                ))}
              </fieldset>
            ) : (
              <Thumb
                key={item.id}
                item={item}
                current={index === at}
                onPick={onPick}
              />
            ),
          )}
      </div>
    </div>
  );
}
