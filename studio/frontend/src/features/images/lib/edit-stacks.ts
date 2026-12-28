// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryImage } from "../api";

type Sourced = Pick<GalleryImage, "id" | "sources" | "unfinished">;

export interface StripStack<T> {
  image: T;
  versions: T[];
}

export function editStacks<T extends Sourced>(images: readonly T[], stacked: boolean): StripStack<T>[] {
  if (!stacked) return images.map((image) => ({ image, versions: [image] }));
  const parents = new Map<string, string>();
  for (const image of images) {
    const source = image.sources?.init?.id;
    if (source && !image.unfinished) parents.set(image.id, source);
  }
  function originalOf(id: string): string {
    let source = parents.get(id);
    if (!source || !parents.has(source)) return source ?? id;
    const path = new Set<string>();
    while (source) {
      path.add(id);
      if (path.has(source)) return id;
      id = source;
      source = parents.get(id);
    }
    for (const child of path) parents.set(child, id);
    return id;
  }
  const stacks = new Map<string, StripStack<T>>();
  for (const image of images) {
    const original = originalOf(image.id);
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
