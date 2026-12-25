// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { editStacks } from "@/features/images/lib/edit-stacks";
import type { LibraryItem } from "@/features/library";

export type WallMedia = "image" | "video" | "audio";
/** Pictures made from a prompt, or from another picture. */
export type WallOrigin = "all" | "created" | "edits";

export const wallMedia = (id: string): WallMedia | null => {
  const kind = id.slice(0, id.indexOf(":"));
  return kind === "image" || kind === "video" || kind === "audio" ? kind : null;
};

const AUDIO_RATIO = 1.7;

export function wallRatio(item: LibraryItem): number {
  const kind = wallMedia(item.id);
  if (kind === "audio") return AUDIO_RATIO;
  const { width, height } = item.media ?? {};
  if (width && height) return width / height;
  return kind === "video" ? 16 / 9 : 1;
}

export const wallPrompt = (item: LibraryItem): string =>
  item.media?.prompt || item.name.replace(/\.[a-z0-9]{2,4}$/i, "");

export function pastPrompts(
  items: readonly LibraryItem[],
  kind: WallMedia,
): string[] {
  const made = items
    .filter(
      (item) =>
        wallMedia(item.id) === kind &&
        item.source === "generated" &&
        Boolean(item.media?.prompt?.trim()),
    )
    .sort((a, b) => b.createdAt - a.createdAt);
  return [...new Set(made.map((item) => wallPrompt(item).trim()))];
}

const placeOf = (item: LibraryItem) =>
  item.media?.orderAt ?? item.createdAt / 1000;

/** Generated media: pins first, then newest, or wherever it was dragged. A split song is one tile, not one per stem. */
export function wallItems(
  items: readonly LibraryItem[],
  {
    kind = null,
    query = "",
    starred = null,
    origin = "all",
  }: {
    kind?: WallMedia | null;
    query?: string;
    starred?: ReadonlySet<string> | null;
    origin?: WallOrigin;
  } = {},
): LibraryItem[] {
  const words = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const groups = new Set<string>();
  return items
    .filter((item) => {
      const media = wallMedia(item.id);
      if (!media || item.source !== "generated" || item.archived) return false;
      if (kind && media !== kind) return false;
      if (starred && !starred.has(item.id)) return false;
      if (
        origin !== "all" &&
        (media !== "image" ||
          Boolean(item.media?.edited) !== (origin === "edits"))
      )
        return false;
      if (words.length === 0) return true;
      const text = `${wallPrompt(item)} ${item.name}`.toLowerCase();
      return words.every((word) => text.includes(word));
    })
    .sort(
      (a, b) =>
        (b.media?.pinnedAt ?? 0) - (a.media?.pinnedAt ?? 0) ||
        placeOf(b) - placeOf(a),
    )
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
        item,
      };
    }),
    stacked,
  ).map(({ image, versions }) => ({
    item: image.item,
    versions: versions.map((version) => version.item),
  }));

/** A song's tile stands for every stem. */
export const tileMembers = (
  item: LibraryItem,
  items: readonly LibraryItem[],
): LibraryItem[] => {
  const group = item.audio?.groupId;
  return group
    ? items.filter((other) => other.audio?.groupId === group && !other.archived)
    : [item];
};
