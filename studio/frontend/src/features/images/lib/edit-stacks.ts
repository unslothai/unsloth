// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryImage } from "../api";

type Sourced = Pick<GalleryImage, "id" | "sources" | "unfinished">;

export interface StripStack<T> {
  image: T;
  versions: T[];
}

function originalOf(image: Sourced, byId: ReadonlyMap<string, Sourced>): string {
  const seen = new Set([image.id]);
  let at = image;
  for (;;) {
    // Not finished: never the face of its original's stack.
    const source = at.unfinished ? undefined : at.sources?.init?.id;
    if (!source || seen.has(source)) return at.id;
    seen.add(source);
    const next = byId.get(source);
    if (!next) return source;
    at = next;
  }
}

export function editStacks<T extends Sourced>(images: readonly T[], stacked: boolean): StripStack<T>[] {
  if (!stacked) return images.map((image) => ({ image, versions: [image] }));
  const byId = new Map(images.map((image) => [image.id, image]));
  const stacks = new Map<string, StripStack<T>>();
  for (const image of images) {
    const original = originalOf(image, byId);
    const stack = stacks.get(original);
    if (stack) stack.versions.push(image);
    else stacks.set(original, { image, versions: [image] });
  }
  return [...stacks.values()];
}

export function stackMoves(
  stack: StripStack<Sourced>,
  afterId: string | null,
  order: readonly string[],
): [id: string, afterId: string | null][] {
  const target = afterId === null ? -1 : order.indexOf(afterId);
  const moves: [string, string | null][] = [[stack.image.id, afterId]];
  let previous = stack.image.id;
  for (const version of stack.versions.slice(1)) {
    if (order.indexOf(version.id) > target) break;
    moves.push([version.id, previous]);
    previous = version.id;
  }
  return moves;
}
