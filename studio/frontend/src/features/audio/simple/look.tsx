// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Cancel01Icon,
  MusicThreeIcon,
  Search01Icon,
  Tick02Icon,
  UserIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ComponentProps, ReactNode } from "react";

import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import { cn } from "@/lib/utils";
import { useLibrarySettingsStore } from "@/features/library/settings-store";
import { COLOURS, hashOf } from "../records/colours";

export const SOFT =
  "inline-flex h-9 shrink-0 cursor-pointer items-center justify-center gap-1.5 whitespace-nowrap rounded-full bg-wash-6 px-3.5 text-ui-14 font-medium outline-none transition-colors hover:bg-wash-10 focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-wash-10 disabled:cursor-default disabled:opacity-40 [&_svg]:size-4.5 [&_svg]:shrink-0";
export const STRONG = cn(
  SOFT,
  "bg-foreground text-background hover:bg-foreground hover:opacity-88 aria-expanded:bg-foreground",
);
export const LIFTED =
  "bg-card shadow-[0_0_0_1px_color-mix(in_srgb,var(--foreground)_6%,transparent),0_1px_2px_rgb(0_0_0/0.05)] hover:bg-card hover:shadow-[0_0_0_1px_color-mix(in_srgb,var(--foreground)_16%,transparent),0_1px_3px_rgb(0_0_0/0.08)] aria-expanded:bg-card dark:bg-wash-10 dark:hover:bg-wash-16 dark:aria-expanded:bg-wash-16";
export const ICON =
  "grid size-9 shrink-0 cursor-pointer place-items-center rounded-full text-muted-foreground outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring aria-expanded:bg-wash-8 aria-expanded:text-foreground disabled:cursor-default disabled:opacity-40 [&_svg]:size-4.5";
export const CARD = "rounded-[28px] bg-card shadow-[var(--composer-shadow)]";
export const ROW =
  "group/row relative flex min-w-0 items-center gap-3.5 rounded-[20px] px-2.5 py-2.5 transition-colors hover:bg-wash-4";
export const LIST_HEAD =
  "px-2.5 pb-1 font-sans! text-ui-13 font-normal text-muted-foreground";
export const ON_ROW =
  "opacity-0 transition-opacity group-hover/row:opacity-100 group-focus-within/row:opacity-100 has-[[data-state=open]]:opacity-100 pointer-coarse:opacity-100";
export const CHOICE =
  "flex w-full min-w-0 cursor-pointer items-center gap-3 rounded-[16px] p-1.5 text-left outline-none transition-colors hover:bg-wash-6 focus-visible:bg-wash-6 focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-50";
export const LINK =
  "cursor-pointer rounded-sm font-medium text-foreground underline decoration-foreground/25 underline-offset-4 outline-none hover:decoration-current focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-default disabled:opacity-50";

export const POPUP = "flex-col gap-2 overflow-hidden! rounded-[24px] p-2.5";
export const POPUP_ROOM = 12;

export const DIALOG =
  "corner-squircle dialog-soft-surface bg-background! dark:bg-card! gap-5 max-sm:content-start sm:rounded-[40px]";

export const MENU_BUTTON =
  "size-9! bg-transparent! text-muted-foreground! shadow-none! drop-shadow-none! backdrop-blur-none! hover:bg-wash-8! hover:text-foreground! [&_svg]:size-4.5!";
export const PAGE_TITLE =
  "text-balance font-heading text-[clamp(1.5rem,2.7vw,2.05rem)] font-medium leading-[1.08] tracking-[-0.025em]";

export const ANY_WAY = "text-left [[dir=rtl]_&]:text-right";

export const CARD_TITLE =
  "truncate font-heading text-ui-20 font-medium tracking-[-0.01em] max-sm:line-clamp-2 max-sm:whitespace-normal max-sm:text-ui-18 max-sm:leading-tight";

const coloursOf = (seed: string) => COLOURS[hashOf(seed) % COLOURS.length];

export const colourAt = (at: number) => COLOURS[at % COLOURS.length][1];
export const usePlainArt = () =>
  useLibrarySettingsStore((state) => state.plainAudioArt);

export const scaled = (px: number) =>
  `calc(${px}px * var(--ui-space-scale, 1))`;

const inside = (size: number, share: number) =>
  scaled(size - 2 * Math.round((size * (1 - share)) / 2));

export type ArtSize = number | "fill";
const letterOf = (size: ArtSize) =>
  size === "fill" ? undefined : { fontSize: scaled(size * 0.42), paddingTop: scaled(size * 0.024) };
const boxOf = (size: ArtSize) =>
  size === "fill"
    ? { width: "100%", height: "100%", borderRadius: "inherit" }
    : { width: scaled(size), height: scaled(size), borderRadius: "50%" };

type Four = readonly [light: string, main: string, next: string, last: string];
const blend = ([light, main, next, last]: Four, hash: number) => {
  const some = (shift: number, from: number, span: number) => from + ((hash >>> shift) % span);
  const way = hash & 1 ? 1 : -1;
  const glow = (colour: string, angle: number, far: number, wide: number, tall: number) => {
    const to = ((some(3, 0, 360) + way * angle) * Math.PI) / 180;
    const at = `${Math.round(50 + Math.cos(to) * far)}% ${Math.round(50 + Math.sin(to) * far)}%`;
    return `radial-gradient(${wide}% ${tall}% at ${at}, ${colour}, ${colour}bf 28%, ${colour}66 54%, ${colour}21 78%, transparent)`;
  };
  return [
    glow(light, 0, 42, some(7, 66, 30), some(11, 52, 26)),
    glow(last, some(15, 170, 50), 48, some(13, 64, 30), some(16, 78, 28)),
    glow(next, some(9, 85, 45), 38, some(18, 88, 30), some(20, 70, 30)),
    main,
  ].join(", ");
};

const initials = typeof Intl.Segmenter === "function" ? new Intl.Segmenter() : null;

function firstLetter(name: string) {
  const text = name.trimStart();
  return (initials?.segment(text).containing(0)?.segment ?? text[Symbol.iterator]().next().value)?.toUpperCase();
}

export function Voice({
  name,
  size,
  letter = true,
  colour,
  className,
}: {
  name: string | null;
  size: ArtSize;
  colour?: number;
  letter?: boolean;
  className?: string;
}) {
  const plain = usePlainArt();
  if (plain && colour === undefined)
    return letter && name ? (
      <span
        aria-hidden={true}
        className={cn(
          "grid shrink-0 place-items-center bg-wash-6 font-heading font-semibold text-foreground/75",
          className,
        )}
        style={{ ...boxOf(size), ...letterOf(size) }}
      >
        {firstLetter(name)}
      </span>
    ) : (
      <IconTile icon={UserIcon} size={size} className={className} />
    );
  const colours: Four = name
    ? colour === undefined
      ? coloursOf(name)
      : COLOURS[colour]
    : ["#eceef1", "#c3c9d2", "#b1b8c4", "#98a1af"];
  return (
    <span
      aria-hidden={true}
      className={cn(
        "grid shrink-0 place-items-center overflow-hidden font-heading font-semibold text-white",
        className,
      )}
      style={{
        ...boxOf(size),
        ...letterOf(size),
        background: blend(colours, hashOf(name ?? "")),
      }}
    >
      {letter && name ? firstLetter(name) : null}
    </span>
  );
}

export function Cover({
  seed,
  size,
  bare = false,
}: {
  seed: string;
  size: ArtSize;
  bare?: boolean;
}) {
  return <IconTile icon={bare ? null : MusicThreeIcon} seed={seed} size={size} />;
}

const YIELDS =
  "transition-opacity group-hover/library-card:opacity-0 group-hover/tile:opacity-0 group-focus-within/library-card:opacity-0 group-focus-within/tile:opacity-0";
export const TAKES_PLACE =
  "opacity-0 data-playing:opacity-100 group-hover/library-card:opacity-100 group-hover/tile:opacity-100 group-focus-within/library-card:opacity-100 group-focus-within/tile:opacity-100 pointer-coarse:not-data-playing:pointer-events-none";

export function IconTile({
  icon,
  size,
  seed,
  yields = false,
  bare = false,
  className,
}: {
  icon: IconSvgElement | null;
  size: ArtSize;
  seed?: string;
  yields?: boolean;
  bare?: boolean;
  className?: string;
}) {
  const plain = usePlainArt();
  const colours =
    seed === undefined || plain
      ? null
      : COLOURS[(hashOf(seed) >>> 17) % COLOURS.length];
  const share = size === "fill" ? "34%" : inside(size, 0.46);
  return (
    <span
      aria-hidden={true}
      className={cn(
        "grid shrink-0 place-items-center",
        colours ? "text-white" : "bg-wash-6 text-foreground/75",
        className,
      )}
      style={{
        ...boxOf(size),
        background: colours ? blend(colours, hashOf(seed ?? "")) : undefined,
      }}
    >
      {icon && (
        <HugeiconsIcon
          icon={icon}
          strokeWidth={1.6}
          className={cn(yields && YIELDS, bare && "opacity-0")}
          style={{ width: share, height: share }}
        />
      )}
    </span>
  );
}

export function PlayMark({
  playing,
  className,
}: { playing: boolean; className?: string }) {
  return (
    <span
      aria-hidden={true}
      className={cn(
        "absolute inset-0 m-auto grid size-7 place-items-center rounded-full bg-foreground text-background transition-opacity",
        className,
      )}
    >
      {playing ? (
        <HugeiconsIcon icon={PauseIcon} className="size-3" />
      ) : (
        <PlayIcon className="size-3" />
      )}
    </span>
  );
}

export function ArtPlay({
  playing,
  title,
  shows,
  onClick,
  children,
}: {
  playing: boolean;
  title: string;
  shows: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={`${playing ? "Pause" : "Play"} ${title}`}
      title={playing ? "Pause" : "Play"}
      className="group/play relative grid cursor-pointer place-items-center rounded-full outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
    >
      {children}
      <PlayMark
        playing={playing}
        className={cn(
          "group-hover/row:opacity-100 group-focus-visible/play:opacity-100",
          shows && "pointer-coarse:opacity-100",
          playing ? "opacity-100" : "opacity-0",
        )}
      />
    </button>
  );
}

export function RowTick({ ticked }: { ticked: boolean }) {
  return (
    <span
      aria-hidden={true}
      className={cn(
        "pointer-events-none grid size-5 shrink-0 place-items-center rounded-full border-[1.5px] [&_svg]:size-3.5",
        ticked ? "border-foreground bg-foreground text-background" : "border-muted-foreground/50",
      )}
    >
      {ticked && <HugeiconsIcon icon={Tick02Icon} strokeWidth={2.5} />}
    </span>
  );
}

export function PlayDot({
  playing,
  name,
  size = 36,
  className,
  ...button
}: ComponentProps<"button"> & {
  playing: boolean;
  name: string;
  size?: number;
}) {
  return (
    <button
      type="button"
      aria-label={`${playing ? "Pause" : "Play"} ${name}`}
      title={playing ? "Pause" : "Play"}
      className={cn(
        "grid shrink-0 cursor-pointer place-items-center rounded-full bg-foreground text-background outline-none transition-transform hover:scale-105 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background motion-reduce:transition-none disabled:cursor-default disabled:opacity-40",
        className,
      )}
      style={{ width: scaled(size), height: scaled(size) }}
      {...button}
    >
      {playing ? (
        <HugeiconsIcon
          icon={PauseIcon}
          style={{ width: inside(size, 0.44), height: inside(size, 0.44) }}
        />
      ) : (
        <PlayIcon style={{ width: inside(size, 0.44), height: inside(size, 0.44) }} />
      )}
    </button>
  );
}

export function FindField({
  label,
  value,
  onChange,
}: { label: string; value: string; onChange: (value: string) => void }) {
  return (
    <div className="flex h-10 shrink-0 items-center gap-2.5 rounded-full bg-wash-5 px-3.5 text-muted-foreground">
      <HugeiconsIcon
        icon={Search01Icon}
        strokeWidth={1.75}
        className="size-4.5 shrink-0"
      />
      <input
        type="search"
        aria-label={label}
        placeholder={label}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="min-w-0 flex-1 bg-transparent text-ui-14 text-foreground outline-none placeholder:text-muted-foreground [&::-webkit-search-cancel-button]:hidden"
      />
      {value && (
        <button
          type="button"
          aria-label="Clear the search"
          title="Clear"
          onClick={(event) => {
            onChange("");
            event.currentTarget.parentElement?.querySelector("input")?.focus();
          }}
          className="-mr-1.5 grid size-7 pointer-coarse:size-9 shrink-0 cursor-pointer place-items-center rounded-full outline-none transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          <HugeiconsIcon icon={Cancel01Icon} strokeWidth={1.75} className="size-4" />
        </button>
      )}
    </div>
  );
}

export function LoadFailed({
  busy = false,
  onRetry,
  children,
}: { busy?: boolean; onRetry: () => void; children: ReactNode }) {
  return (
    <div role="alert" className="flex flex-wrap items-center gap-3 rounded-[20px] bg-wash-4 p-4">
      <p className="flex-1 text-ui-14 text-muted-foreground">{children}</p>
      <button type="button" disabled={busy} onClick={onRetry} className={SOFT}>
        Try again
      </button>
    </div>
  );
}

export function RowEnd({
  says,
  quick,
  held = false,
  off = false,
  className,
  children,
}: {
  says: ReactNode;
  quick?: ReactNode;
  held?: boolean;
  off?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <span className="relative flex shrink-0 items-center gap-0.5">
      <span className="grid items-center justify-items-end *:col-start-1 *:row-start-1">
        <span
          className={cn(
            "pointer-events-none whitespace-nowrap pr-1.5 text-right text-ui-13 tabular-nums text-muted-foreground transition-opacity max-sm:hidden",
            quick &&
              !off &&
              "group-hover/row:opacity-0 group-focus-within/row:opacity-0 pointer-coarse:opacity-100!",
            quick && held && "opacity-0",
            className,
          )}
        >
          {says}
        </span>
        {quick && (
          <span
            className={cn(
              ON_ROW,
              "flex items-center pointer-coarse:hidden",
              held && "opacity-100",
              off && "invisible",
            )}
          >
            {quick}
          </span>
        )}
      </span>
      <span className={cn("flex items-center", off && "invisible")}>
        {children}
      </span>
    </span>
  );
}

export function Pick({
  on,
  className,
  ...button
}: ComponentProps<"button"> & { on: boolean }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      className={cn(on ? STRONG : SOFT, className)}
      {...button}
    />
  );
}

export function SmallButton({
  icon,
  label,
  className,
  ...button
}: ComponentProps<"button"> & { icon: IconSvgElement; label: string }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      className={cn(ICON, className)}
      {...button}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} />
    </button>
  );
}
