// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The server can finish saving before the direct POST reaches the page. Refresh on
// the falling edge only. Idle alone cannot tell us which request finished, so the
// POST still owns selection, errors and advancing to the next run.
export function createGalleryIdleRefresh(refresh: () => void) {
  let wasActive = false;
  const poll = (active: boolean) => {
    const becameIdle = wasActive && !active;
    wasActive = active;
    if (becameIdle) refresh();
  };

  // A record exposed by the refresh may already have been archived or deleted
  // by the time its original response arrives.
  const removed = new Set<string>();
  return {
    poll,
    removed,
    remaining<T extends { id: string }>(images: T[]): T[] {
      return images.filter((image) => !removed.has(image.id));
    },
  };
}
