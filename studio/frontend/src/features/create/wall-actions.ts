// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import type { LibraryItem } from "@/features/library/api";
import { useLibraryStore } from "@/features/library/store";
import { readFastApiError } from "@/lib/format-fastapi-error";
import {
  type GalleryKind,
  notifyArchiveChanged,
  notifyGalleryChanged,
} from "@/lib/gallery-flags";
import { settleEach } from "@/lib/settle-each";
import { toast } from "@/lib/toast";
import { offerUndoDelete } from "@/lib/undoable-delete";

import { type WallMedia, wallMedia } from "./wall-items";

const GALLERY: Record<
  WallMedia,
  { path: string; kind: GalleryKind; noun: string }
> = {
  image: { path: "images", kind: "images", noun: "image" },
  video: { path: "video", kind: "videos", noun: "video" },
  audio: { path: "audio", kind: "audio", noun: "clip" },
};

const galleryOf = (id: string) => GALLERY[wallMedia(id) ?? "image"];
export const galleryKindOf = (id: string): GalleryKind => galleryOf(id).kind;
export const fileIdOf = (id: string) => id.slice(id.indexOf(":") + 1);

async function send(
  id: string,
  method: "PATCH" | "POST" | "DELETE",
  {
    body,
    suffix = "",
    keepalive,
    mayBeGone,
  }: {
    body?: object;
    suffix?: string;
    keepalive?: boolean;
    mayBeGone?: boolean;
  } = {},
): Promise<Response> {
  const response = await authFetch(
    `/api/inference/${galleryOf(id).path}/gallery/${encodeURIComponent(fileIdOf(id))}${suffix}`,
    {
      method,
      keepalive,
      ...(body && {
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    },
  );
  if (!response.ok && !(mayBeGone && response.status === 404))
    throw new Error(await readFastApiError(response));
  return response;
}

function announce(ids: readonly string[], archive = false) {
  for (const kind of new Set(ids.map(galleryKindOf))) {
    notifyGalleryChanged(kind);
    if (archive) notifyArchiveChanged(kind);
  }
}

async function change(
  ids: readonly string[],
  patch: Parameters<
    ReturnType<typeof useLibraryStore.getState>["patchMedia"]
  >[1],
  request: (id: string) => Promise<unknown>,
  failure: string,
): Promise<string[]> {
  const done: string[] = [];
  try {
    await useLibraryStore.getState().patchMedia(ids, patch, async () => {
      const results = await settleEach(ids, request);
      results.forEach(
        (result, i) => result.status === "fulfilled" && done.push(ids[i]),
      );
      const failed = results.find((result) => result.status === "rejected");
      if (failed) throw failed.reason;
    });
  } catch (error) {
    toast.error(failure, {
      description: error instanceof Error ? error.message : undefined,
    });
  }
  announce(done, patch.archived !== undefined);
  return done;
}

const setArchived = (
  ids: readonly string[],
  archived: boolean,
  failure: string,
) =>
  change(
    ids,
    { archived },
    (id) => send(id, "PATCH", { body: { archived }, mayBeGone: archived }),
    failure,
  );

const idsOf = (items: readonly LibraryItem[]) => items.map(({ id }) => id);

// What was deleted when the page closed. The browser drops part of many last requests, and those pictures
// would stay in the archive.
const UNFINISHED_KEY = "unsloth_create_unfinished_deletes";

const readUnfinished = (): string[] => {
  try {
    const ids: unknown = JSON.parse(localStorage.getItem(UNFINISHED_KEY) ?? "[]");
    return Array.isArray(ids) ? ids.filter((id) => typeof id === "string") : [];
  } catch {
    return [];
  }
};

function keepUnfinished(ids: readonly string[]) {
  try {
    if (ids.length === 0) localStorage.removeItem(UNFINISHED_KEY);
    else localStorage.setItem(UNFINISHED_KEY, JSON.stringify(ids));
  } catch {
  }
}

/** Ends what a closed page left. A picture restored since then stays. */
export async function finishDeletes() {
  const unfinished = readUnfinished();
  const { items, status } = useLibraryStore.getState();
  if (unfinished.length === 0 || status !== "ready") return;
  const archive = new Set(
    items.filter(({ archived }) => archived).map(({ id }) => id),
  );
  const doomed = unfinished.filter((id) => archive.has(id));
  const results = await settleEach(doomed, (id) =>
    send(id, "DELETE", { mayBeGone: true }),
  );
  keepUnfinished(doomed.filter((_, i) => results[i].status === "rejected"));
  if (doomed.length > 0) announce(doomed, true);
}

export async function deleteFromWall(items: readonly LibraryItem[]) {
  const gone = await setArchived(idsOf(items), true, "Could not delete");
  if (gone.length === 0) return;
  const { noun } = galleryOf(gone[0]);
  offerUndoDelete(
    gone.length === 1
      ? `${noun[0].toUpperCase()}${noun.slice(1)} deleted`
      : `${gone.length} items deleted`,
    {
      undo: async () => {
        await setArchived(gone, false, "Could not restore");
      },
      commit: async (leaving) => {
        const library = useLibraryStore.getState;
        if (!leaving) await library().refresh();
        const kept = new Set(
          library()
            .items.filter(({ archived }) => !archived)
            .map(({ id }) => id),
        );
        const doomed = gone.filter((id) => !kept.has(id));
        const remove = (id: string) =>
          send(id, "DELETE", { keepalive: leaving, mayBeGone: true });
        // A closing page runs nothing later, so all of them go out now.
        if (leaving) {
          keepUnfinished([...readUnfinished(), ...doomed]);
          await Promise.all(doomed.map(remove));
        } else {
          const results = await settleEach(doomed, remove);
          const failed = results.find(({ status }) => status === "rejected");
          if (failed?.status === "rejected") throw failed.reason;
        }
        if (!leaving) announce(gone, true);
      },
    },
  );
}

export async function archiveFromWall(
  items: readonly LibraryItem[],
  openArchive: (kind: GalleryKind) => void,
) {
  const gone = await setArchived(idsOf(items), true, "Could not archive");
  if (gone.length === 0) return;
  toast(gone.length === 1 ? "Archived" : `${gone.length} items archived`, {
    action: {
      label: "View",
      onClick: () => openArchive(galleryKindOf(gone[0])),
    },
  });
}

/** One by one: each place is relative to the one before. */
export async function moveOnWall(
  moves: readonly [id: string, afterId: string | null][],
) {
  try {
    for (const [id, afterId] of moves) {
      await send(id, "POST", {
        suffix: "/move",
        body: { after_id: afterId && fileIdOf(afterId) },
      });
    }
  } catch (error) {
    toast.error("Could not move", {
      description: error instanceof Error ? error.message : undefined,
    });
  }
  announce(moves.map(([id]) => id));
}

export async function addWallItemToProject(
  id: string,
  projectId: string,
): Promise<{ already: boolean }> {
  const response = await send(id, "POST", {
    suffix: "/project",
    body: { project_id: projectId },
  });
  return (await response.json()) as { already: boolean };
}
