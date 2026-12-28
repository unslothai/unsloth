// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";

import {
  downloadLibraryItem,
  downloadLibraryItems,
} from "@/features/library/actions";
import type { LibraryItem } from "@/features/library/api";
import { saveAudio } from "../save-audio";
import { type SoundFormat, clipAs, soundFormats } from "./sound-tools-api";
import { recordTitle } from "./use-record";

export interface RecordDownload {
  id: string;
  label: string;
  note?: string;
  run: () => void;
}

const FORMATS: Record<SoundFormat, { label: string; note: string }> = {
  mp3: { label: "MP3", note: "Small, plays anywhere" },
  wav: { label: "WAV", note: "Full quality" },
  flac: { label: "FLAC", note: "Full quality, smaller" },
  opus: { label: "Opus", note: "Smallest" },
  aac: { label: "AAC", note: "For Apple devices" },
};
const ORDER: readonly SoundFormat[] = ["mp3", "wav", "flac", "aac", "opus"];

export function useRecordDownloads(
  item: LibraryItem,
  members: readonly LibraryItem[],
  split: boolean,
): RecordDownload[] {
  const own = item.id.startsWith("audio:");
  const [formats, setFormats] = useState<SoundFormat[]>(["wav"]);
  useEffect(() => {
    if (!own) return;
    let live = true;
    void soundFormats().then((found) => live && setFormats(found));
    return () => {
      live = false;
    };
  }, [own]);
  if (split)
    return [
      {
        id: "all",
        label: "Every part",
        run: () => void downloadLibraryItems([...members]),
      },
    ];
  if (!own)
    return [
      {
        id: "file",
        label: "Download",
        run: () => void downloadLibraryItem(item),
      },
    ];
  const id = item.id.slice("audio:".length);
  return ORDER.filter((format) => formats.includes(format)).map((format) => ({
    id: format,
    ...FORMATS[format],
    run: () =>
      void saveAudio(
        `${
          recordTitle(item)
            .replace(/[\\/:*?"<>|…]+/g, " ")
            .trim() || "clip"
        }.${format}`,
        null,
        () => clipAs(id, format),
      ),
  }));
}
