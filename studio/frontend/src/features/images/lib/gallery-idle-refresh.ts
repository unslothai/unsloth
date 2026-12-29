// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function createFinishedImageWatch(show: (first: string) => void) {
  const seen = new Set<string>();
  return (finished: string[] = []) => {
    const before = seen.size;
    for (const id of finished) seen.add(id);
    if (seen.size > before) show(finished[0]);
  };
}

// The POST still owns selection, errors and the next run.
export function createGalleryIdleRefresh<T extends { id: string }>(refresh: () => void) {
  let sawActive = false;
  let wasActive = false;
  const poll = (active: boolean) => {
    const becameIdle = wasActive && !active;
    sawActive ||= active;
    wasActive = active;
    if (becameIdle) refresh();
  };

  const removed = new Map<string, T | undefined>();
  return {
    poll,
    get sawActive() {
      return sawActive;
    },
    remove(id: string, archived?: T) {
      removed.set(id, archived);
    },
    restore(id: string) {
      removed.delete(id);
    },
    remaining(images: T[]): T[] {
      return images.filter((image) => !removed.has(image.id));
    },
    available(images: T[]): T[] {
      return images.filter((image) => !removed.has(image.id) || removed.get(image.id));
    },
    archived(): T[] {
      return Array.from(removed.values()).filter((image): image is T => image !== undefined);
    },
  };
}
