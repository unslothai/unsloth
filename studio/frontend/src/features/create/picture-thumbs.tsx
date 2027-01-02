// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ImageAdd01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  memo,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { StripDropLine } from "@/components/gallery-strip-reorder";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import type { LibraryItem } from "@/features/library";
import { useLibraryThumbnail } from "@/features/library/hooks";
import { useLibraryStore } from "@/features/library/store";
import { useStripReorder } from "@/hooks/use-strip-reorder";
import { cn } from "@/lib/utils";

import { keptExamples, useLoadedExampleMarks } from "./example-marks";
import type { WallExample } from "./example-viewer";
import { ExampleStripTile, ItemStripTile } from "./strip-tile";
import { usePictures, useRests } from "./use-wall-stacks";
import { fileIdOf, moveOnWall } from "./wall-actions";
import { tileMoves, wallName } from "./wall-items";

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

export const thumbClass = (current?: boolean) =>
  cn(
    "relative aspect-square shrink-0 overflow-hidden rounded-md bg-muted outline-none transition-opacity focus-visible:ring-2 focus-visible:ring-ring",
    current
      ? "ring-2 ring-foreground ring-offset-2 ring-offset-card"
      : "opacity-75 hover:opacity-100 focus-visible:opacity-100",
  );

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
      data-current={current || undefined}
      title={wallName(item)}
      onClick={() => onPick(item)}
      className={cn(thumbClass(current), className)}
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
              "flex aspect-square shrink-0 items-center justify-center rounded-md bg-wash-8 text-muted-foreground outline-none transition-colors hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
              className,
            )}
          >
            <HugeiconsIcon
              icon={ImageAdd01Icon}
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
const EMPTY: ReadonlySet<string> = new Set();

export function PictureGrid({
  active,
  kind,
  onFile,
  onPick,
}: {
  active: boolean;
  kind: "image" | "video";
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
      {stacks.length === 0 && (
        <p className="col-span-3 self-center px-2 text-ui-13 text-muted-foreground">
          Pictures you make show up here too.
        </p>
      )}
      {stacks.slice(0, shown).map(({ item }) => (
        <Thumb key={item.id} item={item} onPick={onPick} />
      ))}
    </div>
  );
}

interface PictureStripProps {
  active: boolean;
  current: string | null;
  examples: readonly WallExample[];
  made: readonly { id: string }[];
  /** A tile shown first, after the upload tile, such as the run in progress. */
  lead?: ReactNode;
  onFile: (file: File) => void;
  onPick: (item: LibraryItem) => void;
  onExample: (example: WallExample) => void;
  /** Called before a picture is moved, so the page can keep what it shows. */
  onReorder?: () => void;
}

/** The page redraws on every key typed: functions that stay the same let the strip rest. */
export function PictureStrip(props: PictureStripProps) {
  const latest = useRef(props);
  useLayoutEffect(() => {
    latest.current = props;
  });
  const [stable] = useState(() => ({
    onFile: (file: File) => latest.current.onFile(file),
    onPick: (item: LibraryItem) => latest.current.onPick(item),
    onExample: (example: WallExample) => latest.current.onExample(example),
    onReorder: () => latest.current.onReorder?.(),
  }));
  return <RestingStrip {...props} {...stable} />;
}

const RestingStrip = memo(function RestingStrip({
  active,
  current,
  examples,
  made,
  onFile,
  onPick,
  onExample,
  lead,
  onReorder,
}: PictureStripProps) {
  const stacks = usePictures(active);
  const rests = useRests(active, stacks.length > 0);
  const status = useLibraryStore((s) => s.status);
  const ready = status === "ready";
  const { marks } = useLoadedExampleMarks(active);
  const offered =
    ready && stacks.length === 0 && !rests ? keptExamples(examples, marks) : [];
  const ref = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(PAGE);
  const at = stacks.findIndex(({ versions }) =>
    versions.some(({ id }) => id === current),
  );
  const refresh = useLibraryStore((s) => s.refresh);
  const moving = useRef(false);
  // Same order as the wall in its own order: a drop or Alt+arrow moves the whole stack.
  const reorder = useStripReorder(
    (id, afterId) => {
      if (moving.current) return;
      const stack = stacks.find(({ item }) => item.id === id);
      if (!stack) return;
      onReorder?.();
      const { items } = useLibraryStore.getState();
      moving.current = true;
      void moveOnWall(tileMoves(stack, afterId, items))
        .then(refresh)
        .finally(() => {
          moving.current = false;
        });
    },
    { axis: "y", dragData: fileIdOf },
  );
  const reorderable = (id: string) => ({
    tile: reorder.tileProps(id),
    className: cn(reorder.draggingId === id && "opacity-40"),
    cue: reorder.cue?.id === id && (
      <StripDropLine edge={reorder.cue.edge} axis="y" />
    ),
  });
  // A batch's last picture arrives in the run reply while the stage still shows the first (or an upload).
  const items = useLibraryStore((s) => s.items);
  const missing = useMemo(() => {
    if (!active) return [];
    const unlisted = current?.startsWith("image:") && at < 0 ? current : null;
    if (status !== "ready" && status !== "idle")
      return unlisted ? [unlisted] : [];
    const listed = new Set(items.map(({ id }) => id));
    const ids = made
      .map(({ id }) => `image:${id}`)
      .filter((id) => !listed.has(id));
    if (unlisted && !ids.includes(unlisted)) ids.unshift(unlisted);
    return ids;
  }, [active, status, current, at, items, made]);
  const tried = useRef<ReadonlySet<string>>(EMPTY);
  useEffect(() => {
    if (!active) {
      tried.current = EMPTY;
      return;
    }
    if (status === "loading") return;
    const fresh = missing.some((id) => !tried.current.has(id));
    tried.current = missing.length > 0 ? new Set(missing) : EMPTY;
    if (fresh) void refresh();
  }, [active, status, missing, refresh]);
  useEffect(() => {
    if (active && current)
      ref.current
        ?.querySelector("[data-current]")
        ?.scrollIntoView({ block: "nearest" });
  }, [active, current]);
  if (!lead && stacks.length === 0 && offered.length === 0 && !rests) return null;
  return (
    <div className="create-rail-clear pointer-events-none absolute top-(--create-top) right-[max(var(--create-edge),calc(50%-60rem*var(--ui-space-scale,1)))] z-20 hidden items-center py-2 beside:flex">
      <div
        ref={ref}
        role="toolbar"
        aria-orientation="vertical"
        aria-label="Pictures"
        {...reorder.stripProps}
        onScroll={({ currentTarget: el }) =>
          el.scrollHeight - el.scrollTop - el.clientHeight < 200 &&
          shown < stacks.length &&
          setShown(shown + PAGE)
        }
        className="pointer-events-auto flex max-h-[min(100%,calc(600px*var(--ui-space-scale,1)))] w-[calc(68px*var(--ui-space-scale,1))] flex-col gap-2 overflow-y-auto create-pane rounded-xl bg-card p-2 shadow-[var(--composer-shadow)] [scrollbar-width:none]!"
      >
        <UploadTile onFile={onFile} />
        {lead}
        {offered.map((example) => (
          <ExampleStripTile key={example.id} example={example} active={active}>
            <button
              type="button"
              aria-label={example.name}
              aria-pressed={example.id === current}
              data-current={example.id === current || undefined}
              title={example.name}
              onClick={() => onExample(example)}
              className={thumbClass(example.id === current)}
            >
              <img
                src={example.src}
                alt=""
                draggable={false}
                className="size-full object-cover"
              />
            </button>
          </ExampleStripTile>
        ))}
        {stacks
          .slice(0, Math.max(shown, at + 1))
          .map(({ item, versions }, index) => {
            const { tile, className, cue } = reorderable(item.id);
            return index === at && versions.length > 1 ? (
              <fieldset
                key={item.id}
                {...tile}
                aria-label="Versions of this picture"
                className={cn(
                  "relative -mx-1 grid min-w-0 gap-2 rounded-xl bg-muted p-1",
                  className,
                )}
              >
                {cue}
                {versions.map((version) => (
                  <ItemStripTile
                    key={version.id}
                    item={version}
                    active={active}
                    tile={{ draggable: true, "data-drag-id": version.id }}
                  >
                    <Thumb
                      item={version}
                      current={version.id === current}
                      onPick={onPick}
                    />
                  </ItemStripTile>
                ))}
              </fieldset>
            ) : (
              <ItemStripTile
                key={item.id}
                item={item}
                active={active}
                tile={tile}
                className={className}
              >
                <Thumb item={item} current={index === at} onPick={onPick} />
                {cue}
              </ItemStripTile>
            );
          })}
      </div>
    </div>
  );
});
