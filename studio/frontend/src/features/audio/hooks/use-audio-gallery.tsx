// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { subscribeGalleryChanged } from "@/lib/gallery-flags";
import { keepUnchanged } from "@/lib/keep-unchanged";
import { toast } from "@/lib/toast";
import {
  type AudioGalleryClip,
  type AudioGalleryCursor,
  audioGalleryCursor,
  listAudioGallery,
} from "../api";
import { PAGE_SIZE } from "../audio-workspace-constants";
import { clipFileName } from "../clip-file-name";
import { saveAudio } from "../save-audio";
import { clipWorkflow } from "../workflows";
import type { AudioHostState } from "./audio-host-state";

const OLDER_PAGE = 200;
const ONE_RETURN_MS = 500;

export async function olderClips(
  before: AudioGalleryCursor | null,
  live: () => boolean,
): Promise<AudioGalleryClip[] | null> {
  const older: AudioGalleryClip[] = [];
  for (let next = before; next && live(); ) {
    const page = await listAudioGallery(0, OLDER_PAGE, next);
    older.push(...page.audio);
    next = page.has_more ? audioGalleryCursor(page) : null;
  }
  return live() ? older : null;
}

export const galleryCache: {
  clips: AudioGalleryClip[];
  selectedId: string | null;
} = { clips: [], selectedId: null };

export function useAudioGallery({ active }: Pick<AudioHostState, "active">) {
  const [fallbackClip, setFallbackClip] = useState<{
    url: string;
    blob?: Blob;
    prompt: string;
    model: string;
    saved: boolean;
    workflow: "speak" | "music" | "clone" | "edit" | "convert" | "separate";
  } | null>(null);
  const fallbackClipRef = useRef(fallbackClip);
  fallbackClipRef.current = fallbackClip;
  const refreshGeneration = useRef(0);
  const [clips, setClips] = useState<AudioGalleryClip[]>(galleryCache.clips);
  const [, setSelectedId] = useState<string | null>(galleryCache.selectedId);

  const refreshGallery = useCallback(async (): Promise<AudioGalleryClip[]> => {
    const generation = ++refreshGeneration.current;
    try {
      const live = () => generation === refreshGeneration.current;
      const page = await listAudioGallery(0, PAGE_SIZE, null);
      const { audio } = page;
      if (!live()) return audio;
      const show = (older: readonly AudioGalleryClip[]) => {
        const newest = new Set(audio.map(({ id }) => id));
        galleryCache.clips = keepUnchanged(
          [...audio, ...older.filter(({ id }) => !newest.has(id))],
          galleryCache.clips,
        );
        setClips(galleryCache.clips);
      };
      show(page.has_more ? galleryCache.clips : []);
      if (page.has_more)
        void olderClips(audioGalleryCursor(page), live).then(
          (older) => older && show(older),
          () => undefined,
        );
      if (
        fallbackClipRef.current?.saved &&
        audio.some(({ id }) => id === galleryCache.selectedId)
      )
        setFallbackClip(null);
      return audio;
    } catch {
      return galleryCache.clips;
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    let last = Number.NEGATIVE_INFINITY;
    // Coming back to the tab sends both events.
    const refreshWhenVisible = () => {
      if (document.hidden || performance.now() - last < ONE_RETURN_MS) return;
      last = performance.now();
      void refreshGallery();
    };
    window.addEventListener("focus", refreshWhenVisible);
    document.addEventListener("visibilitychange", refreshWhenVisible);
    return () => {
      window.removeEventListener("focus", refreshWhenVisible);
      document.removeEventListener("visibilitychange", refreshWhenVisible);
    };
  }, [active, refreshGallery]);
  useEffect(
    () => subscribeGalleryChanged("audio", () => void refreshGallery()),
    [refreshGallery],
  );

  const selectClip = useCallback((id: string, keepFallback = false) => {
    galleryCache.selectedId = id;
    setSelectedId(id);
    const clip = galleryCache.clips.find((candidate) => candidate.id === id);
    const otherPage =
      clip !== undefined &&
      fallbackClipRef.current !== null &&
      clipWorkflow(clip) !== fallbackClipRef.current.workflow;
    if (!keepFallback && !otherPage) setFallbackClip(null);
  }, []);

  const handleDownloadFallbackClip = useCallback(() => {
    if (!fallbackClip) return;
    const { blob } = fallbackClip;
    void saveAudio(
      clipFileName(fallbackClip),
      fallbackClip.url,
      blob ? () => Promise.resolve(blob) : null,
    );
  }, [fallbackClip]);

  const handleCopyPrompt = useCallback(async (text: string) => {
    if (await copyToClipboard(text)) {
      toast.success("Text copied");
    } else {
      toast.error("Could not copy the text.");
    }
  }, []);

  return {
    fallbackClip,
    setFallbackClip,
    clips,
    setSelectedId,
    refreshGallery,
    selectClip,
    handleDownloadFallbackClip,
    handleCopyPrompt,
  };
}

export type AudioGallery = ReturnType<typeof useAudioGallery>;
