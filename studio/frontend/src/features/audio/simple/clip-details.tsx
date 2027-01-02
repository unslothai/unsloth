// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  Download01Icon,
  GoBackward10SecIcon,
  GoForward10SecIcon,
  HeadphonesIcon,
  MoreHorizontalIcon,
  PencilEdit02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { Slider } from "@/components/ui/slider";
import { GalleryItemMenu } from "@/components/gallery-item-menu";
import { WallTileMenu } from "@/features/create";
import { deleteFromWall } from "@/features/create/wall-actions";
import { leaving } from "@/features/create/wall-items";
import type { LibraryItem } from "@/features/library/api";
import {
  SKIP_S,
  playTrack,
  playbackSeconds,
  resumePlayback,
  seekTo,
  setLevel,
  setQuiet,
  skipBy,
  stopLibraryAudioOf,
  usePlayback,
} from "@/features/library/audio-playback";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { useLibraryStore } from "@/features/library/store";
import { prefersReducedMotion } from "@/features/settings";
import { useLocale } from "@/i18n";
import { isImeKey } from "@/lib/ime-key";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { formatMediaTimestamp } from "@/lib/media-metadata";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import type { AudioGalleryClip } from "../api";
import { formatSeconds } from "../components/waveform-peaks";
import { modelLabel } from "../records/getting-ready";
import { RangePanel, type RangeTool } from "../records/range-panel";
import { useRecordDownloads } from "../records/record-download";
import { songRecipe } from "../records/record-name";
import { useItemOutline, useItemSound } from "../records/record-sound";
import {
  type RecordPage,
  type RecordStep,
  beforeId,
  useBefore,
  useFullText,
} from "../records/record-page";
import { RecordWords, type SpokenLine } from "../records/record-words";
import { recordTrack, useRecord } from "../records/use-record";
import { stemLabel } from "../separation-stems";
import { ClipArt } from "./clip-list";
import {
  ANY_WAY,
  CARD,
  CARD_TITLE,
  MENU_BUTTON,
  Pick,
  PlayDot,
  SOFT,
  SmallButton,
} from "./look";
import { PartLane } from "./part-lane";
import { SpeedButton } from "./player";
import { useKeepsFocus } from "./use-keeps-focus";
import { Wave } from "./wave";

export function bringIntoView(card: HTMLElement | null) {
  const page = card?.closest("#simple-scroll");
  if (!(card && page)) return;
  const fits = card.offsetHeight < page.clientHeight - 110;
  card.scrollIntoView({
    block: fits ? "nearest" : "start",
    behavior: prefersReducedMotion() ? "auto" : "smooth",
  });
}

const TOOLS = new Set(["sound", "redo"]);
const nothing = () => undefined;

export interface ClipActions {
  onToggleFavorite: () => void;
  onArchive?: () => void;
  onDelete?: () => void;
  onAddToProject?: (projectId: string) => Promise<{ already: boolean }>;
}

export function ClipDetails({
  item,
  clip,
  page,
  actions,
  onClose,
  onOpenItem,
}: {
  item: LibraryItem;
  clip: AudioGalleryClip | null;
  page: RecordPage;
  actions?: ClipActions;
  onClose: () => void;
  onOpenItem: (id: string) => void;
}) {
  const locale = useLocale();
  const createdTimestamp = formatMediaTimestamp(item.createdAt, locale);
  const items = useLibraryStore((state) => state.items);
  const record = useRecord(item, items);
  const before = useBefore(item, items, clip);
  const [side, setSide] = useState<"before" | "after">("after");
  const old = before !== null && side === "before";
  const { split, members } = record;
  const { sound, length, loaded, playing, track, toggle } = old
    ? before
    : record;
  const outline = useItemOutline(item);
  const text = useFullText(item);
  const sung = item.audio?.workflow === "music";
  const song = sung
    ? songRecipe({ prompt: text, settings: clip?.settings })
    : null;
  const [tool, setTool] = useState<RangeTool | null>(null);
  const [pick, setPick] = useState<readonly [number, number]>([0, 1]);
  const [renaming, setRenaming] = useState(false);
  const [menu, setMenu] = useState(false);
  const favorite = useLibraryFavoritesStore((state) => state.ids.has(item.id));
  const alone = actions !== undefined;
  const downloads = useRecordDownloads(item, members, split);
  const box = useRef<HTMLElement>(null);
  useKeepsFocus(box);
  // biome-ignore lint/correctness/useExhaustiveDependencies: another clip starts afresh
  useEffect(() => {
    setTool(null);
    setSide("after");
    setRenaming(false);
    box.current?.focus({ preventScroll: true });
    if (alone) return;
    const timer = setTimeout(() => bringIntoView(box.current), 160);
    return () => clearTimeout(timer);
  }, [item.id, alone]);
  const jump = useCallback(
    (seconds: number) => {
      if (loaded) {
        seekTo(seconds);
        resumePlayback();
      } else void playTrack(track, seconds);
    },
    [loaded, track],
  );
  const settings = clip?.settings ?? {};
  const lines = Array.isArray(settings.lines)
    ? (settings.lines as SpokenLine[])
    : undefined;
  const about =
    [settings.instructions, song?.about]
      .filter((one): one is string => typeof one === "string")
      .find(Boolean) ?? null;
  const steps = page
    .steps(item, clip)
    .filter(({ id }) => id !== "redo" || page.onRedo);
  const takes = !split && members.length > 1 ? members : [];
  const words = song ? song.lyrics : text;
  const heard = settings.cut !== true || lines !== undefined;
  const spoken = !split && words !== "" && heard;
  const shared = {
    favorite,
    open: menu,
    onOpenChange: setMenu,
    className: MENU_BUTTON,
    leadingItems: (
      <>
        <DropdownMenuItem onSelect={() => setTimeout(() => setRenaming(true))}>
          <HugeiconsIcon
            icon={PencilEdit02Icon}
            strokeWidth={1.75}
            className="size-icon"
          />
          Rename
        </DropdownMenuItem>
        {page.menu?.(item, clip)}
      </>
    ),
  };
  return (
    <section
      ref={box}
      // biome-ignore lint/a11y/noNoninteractiveTabindex: opening it moves the focus here
      tabIndex={-1}
      aria-label={record.title}
      onKeyDown={(event) => {
        if (event.defaultPrevented) return;
        if (event.target === event.currentTarget) {
          const by = { ArrowRight: 5, ArrowLeft: -5 }[event.key];
          if (event.key === " ") toggle();
          else if (by && loaded) skipBy(by);
          if (event.key === " " || by) event.preventDefault();
        }
        if (event.key !== "Escape") return;
        event.stopPropagation();
        if (tool) setTool(null);
        else onClose();
      }}
      className={cn(
        "grid min-w-0 gap-5 outline-none",
        !alone && [CARD, "simple-in scroll-my-5 p-5"],
      )}
    >
      <header className="flex min-w-0 items-center gap-3.5">
        <ClipArt item={item} size={48} />
        <div className="grid min-w-0 flex-1 gap-0.5">
          {renaming ? (
            <input
              // biome-ignore lint/a11y/noAutofocus: the menu item asked for it
              autoFocus={true}
              aria-label="Name"
              defaultValue={record.title}
              maxLength={200}
              onFocus={(event) => event.target.select()}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !isImeKey(event.nativeEvent))
                  event.currentTarget.blur();
                if (event.key !== "Escape") return;
                event.preventDefault();
                setRenaming(false);
              }}
              onBlur={(event) => {
                const name = event.target.value.trim();
                setRenaming(false);
                if (!name || name === record.title) return;
                void useLibraryStore
                  .getState()
                  .patchItem(item.id, { name })
                  .catch(() => toast.error("Could not rename it"));
              }}
              className="-mx-2 w-full rounded-lg bg-wash-6 px-2 font-heading text-ui-20 font-medium outline-none"
            />
          ) : (
            <h2
              dir="auto"
              onDoubleClick={() => setRenaming(true)}
              className={cn(ANY_WAY, CARD_TITLE)}
            >
              {record.title}
            </h2>
          )}
          <p className="flex min-w-0 text-ui-14 text-muted-foreground" title={about ?? undefined}>
            <span className="truncate">{about ?? record.line}</span>
            {item.audio?.model && (
              <span className="max-w-[45%] shrink-0 truncate max-sm:hidden" title={`Made with ${item.audio.model}`}>
                <span className="whitespace-pre"> · </span>
                <span translate="no">{modelLabel(item.audio.model)}</span>
              </span>
            )}
            {createdTimestamp && (
              <span className="shrink-0 tabular-nums max-sm:hidden" title={createdTimestamp}>
                <span className="whitespace-pre"> · </span>
                {createdTimestamp}
              </span>
            )}
          </p>
        </div>
        <div className="flex items-center">
          <span className={cn("contents", !actions && "max-sm:hidden")}>
          {downloads.length === 1 ? (
            <SmallButton
              icon={Download01Icon}
              label="Download"
              onClick={downloads[0].run}
            />
          ) : (
            <DropdownMenu>
              <DropdownMenuTrigger asChild={true}>
                <SmallButton icon={Download01Icon} label="Download" />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="create-menu w-56">
                {downloads.map(({ id, label, note, run }) => (
                  <DropdownMenuItem key={id} onClick={run}>
                    {label}
                    {note && (
                      <span className="ml-auto pl-4 text-ui-12 text-muted-foreground">
                        {note}
                      </span>
                    )}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
          </span>
          <span className="flex [&>span]:opacity-100!">
            {actions ? (
              <GalleryItemMenu
                {...shared}
                variant="overlay"
                noun="clip"
                archived={false}
                onToggleFavorite={actions.onToggleFavorite}
                onToggleArchive={actions.onArchive}
                onDelete={actions.onDelete ?? nothing}
                onAddToProject={actions.onAddToProject}
              />
            ) : (
              <WallTileMenu
                {...shared}
                item={item}
                active={true}
                alone={!split}
                onGone={() => {
                  const { next } = leaving(item, items);
                  if (next) onOpenItem(next);
                  else onClose();
                }}
              />
            )}
          </span>
          <SmallButton icon={Cancel01Icon} label="Close" onClick={onClose} />
        </div>
      </header>

      {(before || takes.length > 0) && !tool && (
        <div className="flex flex-wrap gap-1.5" role="group" aria-label={before ? "Compare" : "Takes"}>
          {before
            ? (["before", "after"] as const).map((one) => (
                <Pick
                  key={one}
                  on={side === one}
                  onClick={() => {
                    if (side === one) return;
                    const next = one === "before" ? before : record;
                    const share = length ? playbackSeconds() / length : 0;
                    if (loaded)
                      void playTrack(next.track, share * (next.length ?? 0));
                    setSide(one);
                  }}
                >
                  {one === "before" ? "Before" : "After"}
                </Pick>
              ))
            : takes.map((take, i) => (
                <Pick
                  key={take.id}
                  on={take.id === item.id}
                  onClick={() => {
                    if (take.id === item.id) return;
                    if (playing)
                      void playTrack(recordTrack(take, [take]), playbackSeconds());
                    onOpenItem(take.id);
                  }}
                >
                  Take {i + 1}
                </Pick>
              ))}
        </div>
      )}

      {tool && before && (
        <p className="text-ui-14 text-muted-foreground">Editing the After clip</p>
      )}

      {split ? (
        <Lanes
          members={members}
          loaded={loaded}
          playing={playing}
          length={length}
          onToggle={toggle}
          onSeek={jump}
          onStart={() => !loaded && void playTrack(track)}
          page={page}
          onDelete={
            alone
              ? undefined
              : (part) => {
                  const next = members.find(({ id }) => id !== part.id);
                  if (part.id === item.id && next) onOpenItem(next.id);
                  void deleteFromWall([part]);
                }
          }
        />
      ) : (
        <div className="flex items-center gap-4">
          {!tool && (
            <span className="flex shrink-0 items-center gap-1">
              {alone && (
                <SmallButton
                  icon={GoBackward10SecIcon}
                  label={`Back ${SKIP_S} seconds`}
                  disabled={!loaded}
                  onClick={() => skipBy(-SKIP_S)}
                  className="max-sm:hidden"
                />
              )}
              <PlayDot
                playing={playing}
                name={record.title}
                size={48}
                onClick={toggle}
              />
              {alone && (
                <SmallButton
                  icon={GoForward10SecIcon}
                  label={`Forward ${SKIP_S} seconds`}
                  disabled={!loaded}
                  onClick={() => skipBy(SKIP_S)}
                  className="max-sm:hidden"
                />
              )}
            </span>
          )}
          <Wave
            sound={sound ?? (old ? null : outline)}
            length={length}
            loaded={loaded}
            playing={playing}
            height={60}
            name={record.title}
            onSeek={tool ? undefined : jump}
            pick={tool ? pick : null}
            onPick={tool ? setPick : undefined}
            className="flex-1"
          />
          {!tool && (
            <span className="flex shrink-0 items-center gap-1 text-ui-13 tabular-nums text-muted-foreground">
              <span className="min-w-10 text-right">{formatSeconds(length)}</span>
              {alone && <SpeedButton className="max-sm:hidden" />}
            </span>
          )}
        </div>
      )}

      {tool ? (
        <RangePanel
          tool={tool}
          item={item}
          length={length ?? 0}
          pick={pick}
          onPick={setPick}
          onClose={() => setTool(null)}
          onMade={onOpenItem}
          onRedo={
            clip && page.onRedo
              ? (range) => page.onRedo?.(clip, range)
              : undefined
          }
        />
      ) : (
        <>
          {spoken && (
            <RecordWords
              text={words}
              lines={lines}
              sung={sung}
              sound={record.sound}
              seconds={record.length}
              loaded={record.loaded}
              playing={record.playing}
              onJump={jump}
            />
          )}
          <div className="flex flex-wrap gap-2">
            {steps.map(({ id, label, icon, run }) => (
              <button
                key={id}
                type="button"
                onClick={() => {
                  if (!TOOLS.has(id)) return run();
                  stopLibraryAudioOf([beforeId(item.id)]);
                  setSide("after");
                  setTool(id as RangeTool);
                }}
                className={SOFT}
              >
                <HugeiconsIcon icon={icon} strokeWidth={1.75} />
                {label}
              </button>
            ))}
          </div>
        </>
      )}
    </section>
  );
}

function Lanes({
  members,
  loaded,
  playing,
  length,
  onToggle,
  onSeek,
  onStart,
  page,
  onDelete,
}: {
  members: readonly LibraryItem[];
  loaded: boolean;
  playing: boolean;
  length: number | null;
  onToggle: () => void;
  onSeek: (seconds: number) => void;
  onStart: () => void;
  page: RecordPage;
  onDelete?: (part: LibraryItem) => void;
}) {
  const playback = usePlayback();
  const quiet = loaded ? playback.quiet : new Set<string>();
  const levels = loaded ? playback.levels : {};
  const toggle = (id: string) => {
    const next = new Set(quiet);
    if (!next.delete(id)) next.add(id);
    onStart();
    setQuiet(next);
  };
  const others = (id: string) =>
    members.filter((part) => part.id !== id).map((part) => part.id);
  const isAlone = (id: string) =>
    !quiet.has(id) && others(id).every((other) => quiet.has(other));
  return (
    <div className="grid gap-4">
      <div className="flex items-center gap-4">
        <PlayDot playing={playing} name="all parts" size={48} onClick={onToggle} />
        <span className="text-ui-14 text-muted-foreground">
          Press a name to turn that part off.
        </span>
      </div>
      <ul className="grid gap-1.5" aria-label="Parts">
        {members.map((part) => (
          <Part
            key={part.id}
            part={part}
            off={quiet.has(part.id)}
            loaded={loaded}
            playing={playing}
            length={length}
            onToggle={() => toggle(part.id)}
            onSeek={onSeek}
            level={levels[part.id] ?? 1}
            onLevel={(level) => {
              onStart();
              setLevel(part.id, level);
            }}
            alone={isAlone(part.id)}
            onAlone={() => {
              onStart();
              setQuiet(new Set(isAlone(part.id) ? [] : others(part.id)));
            }}
            steps={page.partSteps?.(part, null) ?? []}
            onDelete={onDelete && (() => onDelete(part))}
          />
        ))}
      </ul>
    </div>
  );
}

const LANE_ITEM =
  "flex w-full cursor-pointer items-center gap-2.5 rounded-xl px-3 py-2 text-left text-ui-14 outline-none hover:bg-wash-6 focus-visible:ring-2 focus-visible:ring-ring [&_svg]:size-4.5";

function Part({
  part,
  off,
  loaded,
  playing,
  length,
  onToggle,
  onSeek,
  level,
  onLevel,
  alone,
  onAlone,
  steps,
  onDelete,
}: {
  part: LibraryItem;
  off: boolean;
  loaded: boolean;
  playing: boolean;
  length: number | null;
  onToggle: () => void;
  onSeek: (seconds: number) => void;
  level: number;
  onLevel: (level: number) => void;
  alone: boolean;
  onAlone: () => void;
  steps: readonly RecordStep[];
  onDelete?: () => void;
}) {
  const sound = useItemSound(part);
  const name = stemLabel(part.audio?.role ?? "");
  const [more, setMore] = useState(false);
  return (
    <PartLane
      name={name}
      sound={sound}
      length={length}
      off={off}
      loaded={loaded}
      playing={playing}
      onToggle={onToggle}
      onSeek={onSeek}
    >
      <Popover open={more} onOpenChange={setMore}>
        <PopoverTrigger asChild={true}>
          <SmallButton icon={MoreHorizontalIcon} label={`More for ${name}`} />
        </PopoverTrigger>
        <PopoverContent align="end" sideOffset={6} className="create-menu w-56 gap-0 p-1.5">
          <div className="flex items-center gap-4 px-3 py-2.5 text-ui-14">
            <span aria-hidden={true}>Volume</span>
            <Slider
              aria-label={`Volume of ${name}`}
              min={0}
              max={1}
              step={0.02}
              value={[off ? 0 : level]}
              onValueChange={([next]) => {
                if (off) onToggle();
                onLevel(next);
              }}
            />
          </div>
          <button type="button" onClick={onAlone} className={LANE_ITEM}>
            <HugeiconsIcon icon={HeadphonesIcon} strokeWidth={1.75} />
            {alone ? "Hear every part" : "Hear only this"}
          </button>
          {steps.map(({ id, label, icon, run }) => (
            <button
              key={id}
              type="button"
              onClick={() => {
                setMore(false);
                run();
              }}
              className={LANE_ITEM}
            >
              <HugeiconsIcon icon={icon} strokeWidth={1.75} />
              {label}
            </button>
          ))}
          {onDelete && (
            <button
              type="button"
              onClick={() => {
                setMore(false);
                onDelete();
              }}
              className={cn(LANE_ITEM, "text-destructive")}
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} />
              Delete
            </button>
          )}
        </PopoverContent>
      </Popover>
    </PartLane>
  );
}
