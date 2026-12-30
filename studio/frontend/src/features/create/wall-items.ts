// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { editStacks, stackMoves } from "@/features/images/lib/edit-stacks";
import type { LibraryItem } from "@/features/library";
import { matchesSearch, searchTerms } from "@/lib/search-match";

export type WallMedia = "image" | "video" | "audio";
const AUDIO_TOOLS = [
  "speak",
  "clone",
  "edit",
  "convert",
  "music",
  "separate",
] as const;
export type AudioTool = (typeof AUDIO_TOOLS)[number];
export type WallOrigin = "all" | "created" | "edits" | AudioTool;

const isAudioTool = (origin: WallOrigin) =>
  AUDIO_TOOLS.some((tool) => tool === origin);

export function originOn(
  kind: WallMedia | null,
  origin: WallOrigin,
): WallOrigin {
  const fits =
    kind === "audio" ? isAudioTool(origin) : kind !== "video" && !isAudioTool(origin);
  return fits ? origin : "all";
}

export const wallMedia = (id: string): WallMedia | null => {
  const kind = id.slice(0, id.indexOf(":"));
  return kind === "image" || kind === "video" || kind === "audio" ? kind : null;
};

export function wallRatio(item: LibraryItem): number {
  const kind = wallMedia(item.id);
  const { width, height } = item.media ?? {};
  if (width && height) return width / height;
  return kind === "video" ? 16 / 9 : kind === "audio" ? 4 / 3 : 1;
}

export const finishedItem = (
  items: readonly LibraryItem[],
  known: ReadonlySet<string>,
  kind: WallMedia,
): LibraryItem | undefined =>
  items
    .filter(
      ({ id, archived }) =>
        !archived && !known.has(id) && wallMedia(id) === kind,
    )
    .sort((a, b) => b.createdAt - a.createdAt)[0];

const withoutExtension = (name: string) =>
  name.replace(/\.[a-z0-9]{2,4}$/i, "");

export const wallPrompt = (item: LibraryItem): string =>
  item.media?.prompt || withoutExtension(item.fileName ?? item.name);

const CUT_LENGTH = 500;

// An older backend sends no key, and a cut prompt without one must not match another.
export function promptIdentity({ media }: LibraryItem): string | undefined {
  if (media?.promptKey) return media.promptKey;
  if (media?.promptCut && [...media.prompt].length >= CUT_LENGTH) return undefined;
  return media?.prompt?.trim() || undefined;
}

export function wallName(item: LibraryItem): string {
  const own = item.fileName ?? item.name;
  if (item.name === own) return wallPrompt(item);
  const dot = own.lastIndexOf(".");
  const extension = dot > 0 ? own.slice(dot).toLowerCase() : "";
  return extension && item.name.toLowerCase().endsWith(extension)
    ? item.name.slice(0, -extension.length)
    : item.name;
}

export const hasFavorites = (
  items: readonly LibraryItem[],
  favorites: ReadonlySet<string>,
): boolean =>
  favorites.size > 0 &&
  wallItems(items, { starred: favorites }).length > 0;

export function pastPromptItems(
  items: readonly LibraryItem[],
  kind: WallMedia,
): LibraryItem[] {
  const seen = new Set<string>();
  return items
    .filter(
      (item) =>
        wallMedia(item.id) === kind &&
        item.source === "generated" &&
        !item.archived &&
        Boolean(item.media?.prompt?.trim()),
    )
    .sort((a, b) => b.createdAt - a.createdAt)
    .filter((item) => {
      const prompt = promptIdentity(item);
      if (!prompt) return true;
      if (seen.has(prompt)) return false;
      seen.add(prompt);
      return true;
    });
}

const NOUNS: Record<WallMedia, [one: string, many: string]> = {
  image: ["image", "images"],
  video: ["video", "videos"],
  audio: ["clip", "clips"],
};
const counted = (kind: WallMedia, count: number) =>
  `${count} ${NOUNS[kind][count === 1 ? 0 : 1]}`;

export const making = (kind: WallMedia, count: number) =>
  `Making ${counted(kind, count)}`;
export const ready = (kind: WallMedia, names: readonly string[]) => {
  if (names.length === 0) return "";
  return names.length === 1
    ? `Ready: ${names[0]}`
    : `${counted(kind, names.length)} ready`;
};

const placeOf = (item: LibraryItem) =>
  item.media?.orderAt ?? item.createdAt / 1000;

export function wallItems(
  items: readonly LibraryItem[],
  {
    kind = null,
    starred = null,
    origin = "all",
    query = "",
  }: {
    kind?: WallMedia | null;
    starred?: ReadonlySet<string> | null;
    origin?: WallOrigin;
    query?: string;
  } = {},
): LibraryItem[] {
  const groups = new Set<string>();
  const terms = searchTerms(query);
  return items
    .filter((item) => {
      const media = wallMedia(item.id);
      if (!media || item.source !== "generated" || item.archived) return false;
      if (kind && media !== kind) return false;
      if (starred && !starred.has(item.id)) return false;
      if (
        origin !== "all" &&
        (isAudioTool(origin)
          ? item.audio?.workflow !== origin
          : media !== "image" ||
            Boolean(item.media?.edited) !== (origin === "edits"))
      )
        return false;
      return matchesSearch(terms, wallPrompt(item), item.name);
    })
    .sort((a, b) => placeOf(b) - placeOf(a))
    .filter((item) => {
      const group = item.audio?.groupId;
      if (!group) return true;
      if (groups.has(group)) return false;
      groups.add(group);
      return true;
    });
}

export interface WallStack {
  item: LibraryItem;
  versions: LibraryItem[];
}

export const wallStacks = (
  items: readonly LibraryItem[],
  stacked: boolean,
): WallStack[] =>
  editStacks(
    items.map((item) => {
      const source = item.media?.sourceId;
      return {
        id: item.id,
        sources: source ? { init: { id: `image:${source}` } } : null,
        unfinished: item.unfinished ? item.id : null,
        item,
      };
    }),
    stacked,
  ).map(({ image, versions }) => ({
    item: image.item,
    versions: versions.map((version) => version.item),
  }));

export const tileMembers = (
  item: LibraryItem,
  items: readonly LibraryItem[],
): LibraryItem[] => {
  const group = item.audio?.groupId;
  return group
    ? items.filter((other) => other.audio?.groupId === group && !other.archived)
    : [item];
};

export function leaving(item: LibraryItem, items: readonly LibraryItem[]) {
  const members = tileMembers(item, items);
  if (item.audio?.workflow === "separate") return { gone: members, next: null };
  const next = members.find(({ id }) => id !== item.id)?.id ?? null;
  return { gone: [item], next };
}

export function beside(
  open: LibraryItem | null,
  listed: readonly LibraryItem[],
  before: readonly LibraryItem[],
  items: readonly LibraryItem[],
): readonly LibraryItem[] {
  if (!open || listed.some(({ id }) => id === open.id)) return listed;
  const now = new Map(items.map((item) => [item.id, item]));
  const kept = before.flatMap(({ id }) => {
    const item = now.get(id);
    return item && !item.archived ? [item] : [];
  });
  return kept.length === 0 || kept.some(({ id }) => id === open.id)
    ? kept
    : [open, ...kept];
}

export const starredGroups = (
  items: readonly LibraryItem[],
  favorites: ReadonlySet<string>,
): ReadonlySet<string> =>
  new Set(
    items.flatMap(({ id, audio }) =>
      audio?.groupId && favorites.has(id) ? [audio.groupId] : [],
    ),
  );

export function clockText(seconds: number): string {
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

export function tileMoves(
  { item, versions }: WallStack,
  afterId: string | null,
  items: readonly LibraryItem[],
) {
  const shelf = items
    .filter(
      ({ id, source, archived }) =>
        wallMedia(id) === wallMedia(item.id) &&
        source === "generated" &&
        !archived,
    )
    .sort((a, b) => placeOf(b) - placeOf(a));
  const mine = new Set(
    versions.flatMap((version) =>
      tileMembers(version, shelf).map(({ id }) => id),
    ),
  );
  const rest = shelf.filter(({ id }) => mine.has(id) && id !== item.id);
  return stackMoves(
    {
      image: { id: item.id, sources: null },
      versions: [item, ...rest].map(({ id }) => ({ id, sources: null })),
    },
    afterId,
    shelf.map(({ id }) => id),
  );
}
