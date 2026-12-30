// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import { authFetch } from "@/features/auth";
import type { LibraryItem } from "@/features/library/api";
import { readFastApiError } from "@/lib/format-fastapi-error";
import type { GalleryVideo } from "./api.ts";
import { asClipIds } from "./join-clips-order.ts";

export interface JoinAsk {
  clipIds: string[];
  /** Puts the clips that the first one was continued from in front of it. */
  withPrevious: boolean;
}

export interface JoinPlan {
  clip_ids: string[];
  width: number;
  height: number;
  fps: number;
  duration_s: number;
  encodes: boolean;
  note: string | null;
}

export const useJoinClips = create<{ asked: JoinAsk | null }>(() => ({ asked: null }));

export const canJoin = (items: readonly LibraryItem[]) => {
  const ids = asClipIds(items);
  return ids.length > 1 && ids.length === items.length;
};

export const joinItems = (items: readonly LibraryItem[]) =>
  useJoinClips.setState({ asked: { clipIds: asClipIds(items), withPrevious: false } });

export const joinWithPrevious = (item: LibraryItem) =>
  useJoinClips.setState({ asked: { clipIds: asClipIds([item]), withPrevious: true } });

async function post(body: object, signal: AbortSignal): Promise<Response> {
  const response = await authFetch("/api/inference/video/gallery/join", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw new Error(await readFastApiError(response));
  return response;
}

export async function planJoin({ clipIds, withPrevious }: JoinAsk, signal: AbortSignal): Promise<JoinPlan> {
  const body = { clip_ids: clipIds, with_previous: withPrevious, check: true };
  return (await post(body, signal)).json();
}

/** Aborting the signal closes the connection, which stops the join. */
export async function joinClips(
  clipIds: string[],
  onProgress: (part: number) => void,
  signal: AbortSignal,
): Promise<GalleryVideo> {
  const reader = (await post({ clip_ids: clipIds, progress: true }, signal)).body?.getReader();
  const decoder = new TextDecoder();
  let text = "";
  for (;;) {
    const read = await reader?.read();
    if (!read || read.done) break;
    text += decoder.decode(read.value, { stream: true });
    const lines = text.split("\n");
    text = lines.pop() ?? "";
    for (const line of lines) {
      const { progress, video, error } = JSON.parse(line);
      if (error) throw new Error(error);
      if (video) return video;
      onProgress(progress);
    }
  }
  throw new Error("Studio stopped answering before the clips were joined.");
}
