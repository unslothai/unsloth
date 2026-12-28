// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

import { useCreateView } from "@/features/create/create-store";
import type { LibraryItem } from "@/features/library/api";
import { getPlayback, playTrack } from "@/features/library/audio-playback";
import { runSiblings } from "@/features/library/audio-items";
import { useLibraryStore } from "@/features/library/store";
import { notifyNative } from "@/lib/native-notifications";
import { toast } from "@/lib/toast";
import { microphoneOpen } from "../microphone";
import { recordTitle, recordTrack } from "./use-record";

export const usePlayWhenReady = create<{
  on: boolean;
  set: (on: boolean) => void;
}>()(
  persist((set) => ({ on: true, set: (on) => set({ on }) }), {
    name: "unsloth_audio_play_when_ready",
    version: 1,
  }),
);

const LISTED_WITHIN_MS = 8000;

/** A refresh that another overtakes ends early, so this waits for the item itself. */
function listed(id: string): Promise<LibraryItem | null> {
  const find = () =>
    useLibraryStore.getState().items.find((item) => item.id === id) ?? null;
  const now = find();
  if (now) return Promise.resolve(now);
  return new Promise((resolve) => {
    const end = (item: LibraryItem | null) => {
      clearTimeout(timer);
      stop();
      resolve(item);
    };
    const stop = useLibraryStore.subscribe(() => {
      const item = find();
      if (item) end(item);
    });
    const timer = setTimeout(() => end(null), LISTED_WITHIN_MS);
    void useLibraryStore.getState().refresh();
  });
}

export async function greetNewClip(
  clipId: string,
  onPage: () => boolean,
): Promise<void> {
  const id = `audio:${clipId}`;
  const item = await listed(id);
  if (!item) return;
  const { items } = useLibraryStore.getState();
  const run = runSiblings(items, item);
  const track = recordTrack(item, run.length > 1 ? run : [item]);
  const here = onPage() && !document.hidden;
  if (!here) {
    const name = recordTitle(item);
    toast.success(`${name} is ready`, {
      action: { label: "Play", onClick: () => void playTrack(track) },
    });
    void notifyNative({
      key: id,
      title: "Your audio is ready",
      body: name,
      requestPermission: false,
    });
    return;
  }
  if (useCreateView.getState().dictating || microphoneOpen()) return;
  if (usePlayWhenReady.getState().on && !getPlayback().playing)
    await playTrack(track);
}
