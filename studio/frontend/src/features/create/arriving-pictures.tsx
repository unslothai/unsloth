// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import type { LibraryItem } from "@/features/library";
import { openLibraryImage } from "@/features/library/actions";
import { MAX_UPLOAD_IMAGE_SIDE } from "@/lib/image-fit";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import { COMPOSER_NOTE } from "./composer";
import { readPicture } from "./composer-pictures";

export type PictureSource = File | LibraryItem;

export const ARRIVING_NOTE_MS = 400;

export async function openPicture(
  source: PictureSource | (() => Promise<string>),
  take: (dataUrl: string) => void,
  current?: () => boolean,
): Promise<void> {
  if (typeof source === "function") {
    try {
      const read = await source();
      if (!current || current()) take(read);
    } catch (error) {
      if (current && !current()) return;
      toast.error("Could not read the image", {
        description: error instanceof Error ? error.message : undefined,
      });
    }
    return;
  }
  if (!(source instanceof File)) return openLibraryImage(source, take, current);
  const dataUrl = await readPicture(source, MAX_UPLOAD_IMAGE_SIDE);
  if (dataUrl && (!current || current())) take(dataUrl);
}

export function arrivingNote(slots: readonly string[]): string | null {
  if (slots.length === 0) return null;
  const frames = ["start", "end"].filter((slot) => slots.includes(slot));
  if (frames.length === 2) return "Reading the start and end pictures…";
  if (frames.length === 1) return `Reading the ${frames[0]} picture…`;
  return slots.length === 1 ? "Reading the picture…" : `Reading ${slots.length} pictures…`;
}

/** A dropped or replaced read settles at once: nothing waits for it. */
export function useArrivingPictures(onLost?: () => void) {
  const [slots, setSlots] = useState<readonly string[]>([]);
  const [noted, setNoted] = useState(false);
  const claims = useRef(new Map<string, () => void>());
  const count = useRef(0);
  const show = useCallback(() => {
    const now = [...claims.current.keys()];
    setSlots((before) => (before.length === 0 && now.length === 0 ? before : now));
  }, []);
  const drop = useCallback(
    (slot?: string) => {
      const lost = slot === undefined || claims.current.has(slot);
      for (const key of slot === undefined ? [...claims.current.keys()] : [slot]) {
        claims.current.get(key)?.();
        claims.current.delete(key);
      }
      if (lost) onLost?.();
      show();
    },
    [onLost, show],
  );
  const pick = useCallback(
    (
      into: string | null,
      source: PictureSource | (() => Promise<string>),
      take: (dataUrl: string) => void,
      after?: () => Promise<unknown>,
    ) =>
      new Promise<void>((settle) => {
        const slot = into ?? `picture ${++count.current}`;
        claims.current.get(slot)?.();
        claims.current.set(slot, settle);
        show();
        const current = () => claims.current.get(slot) === settle;
        const land = async () => {
          let read: string | null = null;
          await openPicture(source, (dataUrl) => (read = dataUrl), current);
          if (read === null) return void (current() && onLost?.());
          await after?.();
          if (!current()) return;
          claims.current.delete(slot);
          take(read);
        };
        void land().finally(() => {
          if (current()) claims.current.delete(slot);
          show();
          settle();
        });
      }),
    [onLost, show],
  );
  const busy = slots.length > 0;
  useEffect(() => {
    if (!busy) return;
    const timer = setTimeout(() => setNoted(true), ARRIVING_NOTE_MS);
    return () => {
      clearTimeout(timer);
      setNoted(false);
    };
  }, [busy]);
  useEffect(() => {
    const held = claims.current;
    return () => held.clear();
  }, []);
  return { busy, slots, note: noted ? arrivingNote(slots) : null, pick, drop };
}

export function usePressWhileArriving<Form>(made: string) {
  const [pressed, press] = useState<Form | null>(null);
  const forget = useCallback(() => press(null), []);
  const arriving = useArrivingPictures(forget);
  const note = arriving.note && pressed ? `${arriving.note} ${made} after that.` : arriving.note;
  return { ...arriving, note, pressed, press, forget };
}

export function ArrivingNote({ note, onCancel }: { note: string | null; onCancel: () => void }) {
  if (note === null) return null;
  return (
    <p className={cn(COMPOSER_NOTE, "min-w-60")} role="status">
      {note}{" "}
      <button type="button" className="underline" onClick={onCancel}>
        Cancel
      </button>
    </p>
  );
}
