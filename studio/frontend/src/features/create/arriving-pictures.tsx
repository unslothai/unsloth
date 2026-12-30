// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import type { LibraryItem } from "@/features/library";
import { openLibraryImage } from "@/features/library/actions";
import { MAX_UPLOAD_IMAGE_SIDE } from "@/lib/image-fit";
import { toast } from "@/lib/toast";

import { COMPOSER_NOTE } from "./composer";
import { readPicture } from "./composer-pictures";

export type PictureSource = File | LibraryItem;

/** Most files are read in an instant: only a picture that takes longer is named. */
export const ARRIVING_NOTE_MS = 400;

export async function openPicture(
  source: PictureSource | (() => Promise<string>),
  take: (dataUrl: string) => void,
  current?: () => boolean,
): Promise<void> {
  if (typeof source === "function") {
    const read = await source().catch(() => null);
    if (current && !current()) return;
    if (read) take(read);
    else toast.error("Could not read the image");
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

/** Pictures still being read, by slot: another Start replaces the first one, an End leaves it alone. Without a slot, none is replaced. `after` holds a picture back until an earlier one has landed. A dropped or replaced read settles at once: nothing waits for it. */
export function useArrivingPictures() {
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
      for (const key of slot === undefined ? [...claims.current.keys()] : [slot]) {
        claims.current.get(key)?.();
        claims.current.delete(key);
      }
      show();
    },
    [show],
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
          if (read === null) return;
          await after?.();
          if (current()) take(read);
        };
        void land().finally(() => {
          if (current()) drop(slot);
          settle();
        });
      }),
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
