// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import type { LibraryItem } from "@/features/library";
import { openLibraryImage } from "@/features/library/actions";
import { MAX_UPLOAD_IMAGE_SIDE } from "@/lib/image-fit";

import { COMPOSER_NOTE } from "./composer";
import { readPicture } from "./composer-pictures";

export type PictureSource = File | LibraryItem;

/** Most files are read in an instant: only a picture that takes longer is named. */
export const ARRIVING_NOTE_MS = 400;

export async function openPicture(
  source: PictureSource,
  take: (dataUrl: string) => void,
  current?: () => boolean,
): Promise<void> {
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

/** Pictures still being read, by slot: another Start replaces the first one, an End leaves it alone. Without a slot, none is replaced. `after` holds a picture back until an earlier one has landed. */
export function useArrivingPictures() {
  const [slots, setSlots] = useState<readonly string[]>([]);
  const [noted, setNoted] = useState(false);
  const claims = useRef(new Map<string, symbol>());
  const count = useRef(0);
  const show = useCallback(() => {
    const now = [...claims.current.keys()];
    setSlots((before) => (before.length === 0 && now.length === 0 ? before : now));
  }, []);
  const drop = useCallback(
    (slot?: string) => {
      if (slot === undefined) claims.current.clear();
      else claims.current.delete(slot);
      show();
    },
    [show],
  );
  const pick = useCallback(
    async (into: string | null, source: PictureSource, take: (dataUrl: string) => void, after?: Promise<unknown>) => {
      const slot = into ?? `picture ${++count.current}`;
      const claim = Symbol(slot);
      claims.current.set(slot, claim);
      show();
      const current = () => claims.current.get(slot) === claim;
      try {
        let read: string | null = null;
        await openPicture(source, (dataUrl) => (read = dataUrl), current);
        if (read === null) return;
        await after;
        if (current()) take(read);
      } finally {
        if (current()) drop(slot);
      }
    },
    [drop, show],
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

export function ArrivingNote({ note, onCancel }: { note: string | null; onCancel: () => void }) {
  if (note === null) return null;
  return (
    <p className={COMPOSER_NOTE} role="status">
      {note}{" "}
      <button type="button" className="underline" onClick={onCancel}>
        Cancel
      </button>
    </p>
  );
}
