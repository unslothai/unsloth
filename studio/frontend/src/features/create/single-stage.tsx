// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { FlimSlateIcon, GridViewIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type CSSProperties,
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
import type { LibraryItem } from "@/features/library/api";
import { ClipArt } from "@/features/audio/simple/clip-list";
import {
  useLibraryPreviewUrl,
  useLibraryThumbnail,
} from "@/features/library/hooks";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { useGalleryKeys } from "@/hooks/use-gallery-keys";
import {
  GALLERY_CLIP_DRAG_TYPE,
  GALLERY_ITEM_DRAG_TYPE,
  useStripReorder,
} from "@/hooks/use-strip-reorder";
import { neighbour } from "@/lib/strip-selection";
import { cn } from "@/lib/utils";

import { StopRing } from "./composer";
import { type SingleKind, useCreateView } from "./create-store";
import { type ExampleUse, type WallExample, exampleKey } from "./example-viewer";
import type { WallPending } from "./media-wall";
import { thumbClass, useNearThumbnail } from "./picture-thumbs";
import { previewBlur } from "./run-viewer";
import {
  ExampleStripTile,
  ItemStripTile,
  type StripTileProps,
} from "./strip-tile";
import { fileIdOf } from "./wall-actions";
import { type WallStack, wallMedia, wallName } from "./wall-items";

export interface SingleEntries {
  pending: readonly WallPending[];
  stacks: readonly WallStack[];
  examples: readonly WallExample[];
}

const holds = (stack: WallStack, id: string | null) =>
  stack.versions.some((version) => version.id === id);

const isThere = (
  { pending, stacks, examples }: SingleEntries,
  id: string | null,
) =>
  pending.some((tile) => tile.id === id) ||
  stacks.some((stack) => holds(stack, id)) ||
  examples.some((example) => exampleKey(example) === id);

export function besideTheGone(
  entries: SingleEntries,
  last: { id: string; line: readonly string[] } | null,
): string | null {
  if (!last || isThere(entries, last.id)) return null;
  const at = last.line.indexOf(last.id);
  const nearest = [...last.line.slice(at + 1), ...last.line.slice(0, at).reverse()];
  return nearest.find((id) => isThere(entries, id)) ?? null;
}

export function singleSubject(
  entries: SingleEntries,
  asked: string | null,
): string | null {
  if (isThere(entries, asked)) return asked;
  const { pending, stacks, examples } = entries;
  if (pending.length > 0) return pending[0].id;
  const newest = stacks.reduce<LibraryItem | null>(
    (best, { item }) => (best && best.createdAt >= item.createdAt ? best : item),
    null,
  );
  return newest?.id ?? (examples[0] ? exampleKey(examples[0]) : null);
}

export const singleLine = (
  { pending, stacks, examples }: SingleEntries,
  subject: string | null,
): string[] => [
  ...pending.map(({ id }) => id),
  ...stacks.flatMap((stack) =>
    holds(stack, subject)
      ? stack.versions.map(({ id }) => id)
      : [stack.item.id],
  ),
  ...examples.map((example) => exampleKey(example)),
];

export function SingleMedia({ item }: { item: LibraryItem }) {
  const media = wallMedia(item.id);
  const { url: small, failed } = useLibraryThumbnail(item, media !== "audio");
  const { url, retry } = useLibraryPreviewUrl(
    item,
    media === "audio" ? null : media,
  );
  if (media === "audio") return <ClipArt item={item} size="fill" plain={true} />;
  if (media === "video" && url)
    return (
      <video
        key={item.id}
        src={url}
        poster={small ?? undefined}
        controls={true}
        loop={true}
        playsInline={true}
        onError={() => void retry()}
        className="size-full object-contain"
      />
    );
  return url || small ? (
    <img
      src={url ?? small ?? undefined}
      alt=""
      draggable={false}
      className="size-full object-cover"
    />
  ) : failed ? (
    <HugeiconsIcon
      icon={FlimSlateIcon}
      strokeWidth={1.5}
      className="absolute inset-0 m-auto size-7 text-muted-foreground"
    />
  ) : null;
}

function StripButton({
  id,
  name,
  current,
  onPick,
  children,
}: {
  id: string;
  name: string;
  current: boolean;
  onPick: (id: string) => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={name}
      aria-pressed={current}
      data-current={current || undefined}
      title={name}
      onClick={() => onPick(id)}
      className={cn(thumbClass(current), "cursor-pointer")}
    >
      {children}
    </button>
  );
}

const StripItem = memo(function StripItem({
  item,
  current,
  onPick,
  tile,
  className,
  cue,
}: {
  item: LibraryItem;
  current: boolean;
  onPick: (id: string) => void;
  tile?: StripTileProps;
  className?: string;
  cue?: ReactNode;
}) {
  const { ref, url } = useNearThumbnail<HTMLSpanElement>(item);
  return (
    <ItemStripTile item={item} tile={tile} className={className}>
      <StripButton
        id={item.id}
        name={wallName(item) || item.name}
        current={current}
        onPick={onPick}
      >
        <span ref={ref} className="block size-full">
          {wallMedia(item.id) === "audio" ? (
            <ClipArt item={item} size="fill" plain={true} />
          ) : (
            url && (
              <img
                src={url}
                alt=""
                draggable={false}
                className="size-full object-cover"
              />
            )
          )}
        </span>
      </StripButton>
      {cue}
    </ItemStripTile>
  );
});

function kept<T>(all: Map<string, T>, key: string, make: () => T): T {
  const one = all.get(key) ?? make();
  all.set(key, one);
  return one;
}

const PAGE = 40;
const FOLDED: SingleEntries = { pending: [], stacks: [], examples: [] };

const STRIP_BUTTON =
  "flex shrink-0 cursor-pointer items-center justify-center rounded-md text-muted-foreground outline-none transition-colors hover:bg-wash-10 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring";

const Strip = memo(function Strip({
  entries,
  subject,
  noun,
  onPick,
  onExample,
  onLeave,
  onMove,
}: {
  entries: SingleEntries;
  subject: string | null;
  noun: "images" | "videos";
  onPick: (id: string) => void;
  onExample?: (example: WallExample, use: ExampleUse) => void;
  onLeave: () => void;
  onMove: ((id: string, afterId: string | null) => void) | null;
}) {
  const hidden = useCreateView((s) => s.stripHidden);
  const setHidden = useCreateView((s) => s.setStripHidden);
  const { pending, stacks, examples } = hidden ? FOLDED : entries;
  const ref = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(PAGE);
  const at = stacks.findIndex((stack) => holds(stack, subject));
  const asked = useCreateView(({ query, origin, favorites, sorts }) =>
    JSON.stringify([query, origin, favorites, sorts]),
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: when another one is shown, or the list is searched or sorted
  useLayoutEffect(() => {
    const box = ref.current;
    const now = box?.querySelector<HTMLElement>("[data-current]");
    now?.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (box?.contains(document.activeElement)) now?.focus({ preventScroll: true });
  }, [subject, asked]);
  // The strip lies down under the picture in a narrow window.
  const [flat, setFlat] = useState(false);
  useLayoutEffect(() => {
    const box = ref.current;
    if (!box) return;
    const measure = () => setFlat(getComputedStyle(box).flexDirection === "row");
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, []);
  const axis = flat ? "x" : "y";
  const reorder = useStripReorder((id, afterId) => onMove?.(id, afterId), {
    axis,
    dragData: fileIdOf,
    dragType:
      noun === "images" ? GALLERY_ITEM_DRAG_TYPE : GALLERY_CLIP_DRAG_TYPE,
  });
  // Kept per tile, or every thumbnail redraws at each step of a run.
  // biome-ignore lint/correctness/useExhaustiveDependencies: the arrow keys follow the axis
  const tiles = useMemo(
    () => new Map<string, ReturnType<typeof reorder.tileProps>>(),
    [axis],
  );
  const versionTiles = useMemo(() => new Map<string, StripTileProps>(), []);
  const reorderable = (id: string) => ({
    tile: kept(tiles, id, () => reorder.tileProps(id)),
    className: cn(reorder.draggingId === id && "opacity-40"),
    cue: reorder.cue?.id === id && (
      <StripDropLine edge={reorder.cue.edge} axis={axis} />
    ),
  });
  const label = `Show all ${noun}`;
  const toggle = hidden ? `Show other ${noun}` : `Hide other ${noun}`;
  return (
    <div className="create-rail-clear create-strip pointer-events-none absolute right-[max(var(--create-edge),calc(50%-60rem*var(--ui-space-scale,1)))] top-(--create-top) z-20 flex items-center py-2 under:inset-x-4 under:bottom-[calc(var(--create-dock-top,180px)+0.5rem)]! under:top-auto under:justify-center under:p-0">
      <div
        ref={ref}
        role="toolbar"
        aria-label={noun.replace(/^./, (letter) => letter.toUpperCase())}
        {...(onMove && reorder.stripProps)}
        onScroll={({ currentTarget: el }) =>
          el.scrollHeight - el.scrollTop - el.clientHeight < 200 &&
          el.scrollWidth - el.scrollLeft - el.clientWidth < 200 &&
          shown < stacks.length &&
          setShown(shown + PAGE)
        }
        className="create-pane pointer-events-auto flex max-h-[min(100%,calc(600px*var(--ui-space-scale,1)))] w-[calc(68px*var(--ui-space-scale,1))] flex-col gap-2 overflow-y-auto rounded-xl bg-card p-2 shadow-[var(--composer-shadow)] [scrollbar-width:none]! under:h-[calc(60px*var(--ui-space-scale,1))] under:w-auto under:max-w-full under:flex-row under:overflow-x-auto under:overflow-y-hidden"
      >
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              aria-label={label}
              onClick={onLeave}
              className={cn(STRIP_BUTTON, "aspect-square bg-wash-8")}
            >
              <HugeiconsIcon
                icon={GridViewIcon}
                strokeWidth={1.75}
                className="size-5"
              />
            </button>
          </TooltipTrigger>
          <TooltipContent>{label}</TooltipContent>
        </Tooltip>
        <Tooltip key={toggle}>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              aria-label={toggle}
              aria-expanded={!hidden}
              onClick={() => setHidden(!hidden)}
              className={cn(
                STRIP_BUTTON,
                "-my-1 h-6 under:mx-0 under:my-0 under:h-auto under:w-6",
              )}
            >
              <HugeiconsIcon
                icon={ChevronDownStandardIcon}
                strokeWidth={1.75}
                className={cn(
                  "size-4",
                  hidden ? "under:-rotate-90" : "rotate-180 under:rotate-90",
                )}
              />
            </button>
          </TooltipTrigger>
          <TooltipContent>{toggle}</TooltipContent>
        </Tooltip>
        {pending.map((tile) => (
          <StripButton
            key={tile.id}
            id={tile.id}
            name={tile.label}
            current={tile.id === subject}
            onPick={onPick}
          >
            <span
              data-covered={tile.preview ? "" : undefined}
              className="create-develop absolute inset-0"
            />
            {tile.preview && (
              <img
                src={tile.preview}
                alt=""
                style={previewBlur(tile.progress, 3)}
                className="absolute inset-0 size-full object-cover"
              />
            )}
            <span className="absolute inset-0 grid place-items-center">
              <StopRing progress={tile.progress} square={false} />
            </span>
          </StripButton>
        ))}
        {stacks.slice(0, Math.max(shown, at + 1)).map((stack, index) => {
          const { tile, className, cue } = reorderable(stack.item.id);
          return index === at && stack.versions.length > 1 ? (
            <fieldset
              key={stack.item.id}
              {...tile}
              aria-label="Versions of this one"
              className={cn(
                "relative -mx-1 flex min-w-0 shrink-0 flex-col gap-2 rounded-xl bg-muted p-1 under:-my-1 under:mx-0 under:flex-row",
                className,
              )}
            >
              {cue}
              {stack.versions.map((version) => (
                <StripItem
                  key={version.id}
                  item={version}
                  current={version.id === subject}
                  onPick={onPick}
                  tile={kept(versionTiles, version.id, () => ({
                    draggable: true,
                    "data-drag-id": version.id,
                  }))}
                />
              ))}
            </fieldset>
          ) : (
            <StripItem
              key={stack.item.id}
              item={stack.item}
              current={index === at}
              onPick={onPick}
              tile={tile}
              className={className}
              cue={cue}
            />
          );
        })}
        {examples.map((example) => (
          <ExampleStripTile key={example.id} example={example} onUse={onExample}>
            <StripButton
              id={exampleKey(example)}
              name={example.name}
              current={exampleKey(example) === subject}
              onPick={onPick}
            >
              <img
                src={example.src}
                alt=""
                draggable={false}
                className="size-full object-cover"
              />
            </StripButton>
          </ExampleStripTile>
        ))}
      </div>
    </div>
  );
});

export function SingleStage({
  active,
  kind,
  entries,
  subject,
  ratio,
  width,
  onPick,
  onExample,
  onLeave,
  onMove,
  onRemove,
  children,
}: {
  active: boolean;
  kind: SingleKind;
  entries: SingleEntries;
  subject: string | null;
  ratio: number;
  width?: number;
  onPick: (id: string) => void;
  onExample?: (example: WallExample, use: ExampleUse) => void;
  onLeave: () => void;
  onMove: ((id: string, afterId: string | null) => void) | null;
  onRemove: (id: string) => void;
  children: ReactNode;
}) {
  const stage = useRef<HTMLDivElement>(null);
  const line = singleLine(entries, subject);
  const step = (delta: 1 | -1) => {
    const next = neighbour(line, subject, delta);
    if (next) onPick(next);
  };
  useGalleryKeys(active, stage, {
    step,
    row: (delta) => {
      step(delta);
      return true;
    },
    remove: () => subject && onRemove(subject),
    escape: () => false,
  });
  useEffect(() => {
    if (!active) return;
    const page = stage.current?.closest("[data-media-rail-root]");
    page?.setAttribute("data-single", "");
    return () => page?.removeAttribute("data-single");
  }, [active]);
  return (
    <div
      ref={stage}
      data-testid="single-stage"
      className="flex min-h-0 flex-1 px-[var(--tool-strip,0px)] pt-(--create-top) pb-[calc(var(--create-dock-height,180px)+0.25rem)] under:pb-[calc(var(--create-dock-height,180px)+5rem*var(--ui-space-scale,1))]"
    >
      <div className="relative flex min-w-0 flex-1 px-6 pt-2 pb-4 under:px-4 low:py-1">
        <div className="flex min-w-0 flex-1 items-center justify-center [container-type:size]">
          <div
            key={subject}
            data-wall-id={subject ?? undefined}
            className="media-stage-shadow relative shrink-0 rounded-[14px] shadow-sm"
            style={
              {
                aspectRatio: ratio,
                width: `min(100cqw, 100cqh * ${ratio}${width ? `, ${width}px` : ""})`,
              } as CSSProperties
            }
          >
            {children}
          </div>
        </div>
      </div>
      <Strip
        entries={entries}
        subject={subject}
        noun={kind === "image" ? "images" : "videos"}
        onPick={onPick}
        onExample={onExample}
        onLeave={onLeave}
        onMove={onMove}
      />
    </div>
  );
}

export function SingleWaiting() {
  return (
    <div
      aria-hidden={true}
      className="flex min-h-0 flex-1 px-[var(--tool-strip,0px)] pt-(--create-top) pb-[calc(var(--create-dock-height,180px)+0.25rem)]"
    >
      <div className="flex min-w-0 flex-1 px-6 pt-2 pb-4">
        <div className="flex min-w-0 flex-1 items-center justify-center [container-type:size]">
          <div className="create-wait aspect-square w-[min(100cqw,100cqh)] rounded-[14px] bg-muted" />
        </div>
      </div>
    </div>
  );
}
