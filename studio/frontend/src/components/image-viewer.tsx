// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session-events";
import { Suspense, lazy, useState } from "react";
import { create } from "zustand";

export type PictureEdit = { picture: (type: string) => Promise<Blob | null>; cutout?: boolean; original?: boolean };

export type ViewerImage = {
  key: string;
  title: string;
  fileName: string | ((contentType: string) => string);
  load: () => Promise<Blob>;
  /** Shown when load fails, e.g. for a remote host that blocks CORS reads. */
  fallbackUrl?: string;
  source?: string;
  closeOnClick?: boolean;
  libraryId?: string | (() => Promise<string>);
  remove?: {
    label?: string;
    confirm?: { title: string; description: string };
    run: () => Promise<unknown> | undefined;
  };
  galleryId?: string;
  before?: () => Promise<Blob>;
  madeFrom?: string;
  temporaryChat?: string;
  unsent?: boolean;
  replace?: (edit: PictureEdit) => Promise<boolean>;
};

type ImageViewerState = {
  images: ViewerImage[];
  index: number;
  open: boolean;
  show: (images: ViewerImage[], index?: number) => void;
  close: () => void;
  step: (delta: 1 | -1) => void;
  pick: (key: string) => void;
  extend: (images: ViewerImage[]) => void;
  add: (key: string, image: ViewerImage) => void;
  drop: (key: string) => Promise<void>;
};

let edits: ViewerImage[] = [];

type Place = { put: NonNullable<ViewerImage["replace"]>; holds?: string; edits: number; applied: number; pending: number };
const places = new Map<string, Place>();
export const isInMessage = (key: string): boolean => places.has(key);

function prunePlaces(images: ViewerImage[]) {
  if (!places.size) return;
  const visible = new Set(images.map(({ key }) => key));
  for (const [key, place] of places) if (!place.pending && !visible.has(key)) places.delete(key);
}

export function retainPhoto(key: string) {
  const place = places.get(key);
  if (!place) return;
  place.pending++;
  return () => {
    place.pending--;
    if (!place.pending) prunePlaces(useImageViewerStore.getState().images);
  };
}

export async function placeEdit(from: string, edit: PictureEdit): Promise<((key: string) => void) | undefined> {
  const place = places.get(from);
  if (!place) return;
  const turn = ++place.edits;
  const release = retainPhoto(from);
  try {
    if (!(await place.put(edit))) return;
  } finally {
    release?.();
  }
  // The message changes before the Library save, which can fail or finish out of order.
  if (turn > place.applied) {
    place.applied = turn;
    place.holds = undefined;
  }
  return (key) => {
    if (places.get(from) !== place) return;
    if (turn === place.applied) place.holds = key;
    places.set(key, place);
  };
}

export function holdMessage(key: string): (done: boolean) => void {
  const place = places.get(key);
  if (!place) return () => {};
  const unpin = retainPhoto(key);
  let release: (done: boolean) => void = () => {};
  const ended = new Promise<null>((resolve, reject) => {
    release = (done) => (done ? resolve(null) : reject(new Error("The edit failed.")));
  });
  place.put({ picture: () => ended }).finally(unpin).catch(() => undefined);
  ended.catch(() => undefined);
  return release;
}

function withEdits(images: ViewerImage[]): ViewerImage[] {
  const listed = new Set(images.map((image) => image.key));
  for (const made of edits) {
    const at = listed.has(made.key) ? -1 : images.findIndex((image) => image.key === made.madeFrom);
    if (at < 0) continue;
    images = [...images.slice(0, at + 1), made, ...images.slice(at + 1)];
    listed.add(made.key);
  }
  return images;
}

export const useImageViewerStore = create<ImageViewerState>((set, get) => ({
  images: [],
  index: 0,
  open: false,
  show: (images, index = 0) => {
    if (images.length === 0) return;
    const opened = images[Math.min(Math.max(index, 0), images.length - 1)];
    const all = withEdits(images);
    prunePlaces(all);
    for (const { key, replace } of images) {
      if (!replace) continue;
      const place = places.get(key);
      if (place) place.put = replace;
      else places.set(key, { put: replace, holds: key, edits: 0, applied: 0, pending: 0 });
    }
    set({ images: all, index: all.indexOf(opened), open: true });
  },
  close: () => {
    prunePlaces([]);
    set({ images: [], index: 0, open: false });
  },
  step: (delta) => {
    const { images, index } = get();
    const next = index + delta;
    if (next >= 0 && next < images.length) set({ index: next });
  },
  pick: (key) => {
    const index = get().images.findIndex((image) => image.key === key);
    if (index >= 0) set({ index });
  },
  extend: (images) => {
    const shown = get().images[get().index];
    images = withEdits(images);
    const index = images.findIndex((image) => image.key === shown?.key);
    if (get().open && index >= 0) set({ images: images.map((image, at) => (at === index ? shown : image)), index });
  },
  add: (key, image) => {
    const { images, index, open } = get();
    const at = images.findIndex((other) => other.key === key || other.galleryId === key);
    if (!open || at < 0) return;
    const show = at === index;
    const made = { ...image, madeFrom: images[at].key };
    if (!made.unsent) edits = [...edits, made];
    set({
      images: [...images.slice(0, at + 1), made, ...images.slice(at + 1)],
      index: show ? at + 1 : at < index ? index + 1 : index,
    });
  },
  drop: async (key) => {
    edits = edits.filter((image) => image.key !== key);
    const find = () => get().images.findIndex((image) => image.key === key);
    const place = places.get(key);
    const before = place?.holds === key && get().images.slice(0, Math.max(0, find())).reverse().find((image) => places.get(image.key) === place);
    if (before) (await placeEdit(key, { picture: before.load, original: before.replace !== undefined }))?.(before.key);
    const { images, index, close } = get();
    const at = find();
    if (at < 0) return;
    const left = images.filter((image) => image.key !== key);
    prunePlaces(left);
    if (left.length === 0) close();
    else set({ images: left, index: Math.min(at < index ? index - 1 : index, left.length - 1) });
  },
}));

// Sign-out leaves the app mounted, so drop the last account's images.
if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    edits = [];
    places.clear();
    useImageViewerStore.setState({ images: [], index: 0, open: false });
  });
}

export function openImageViewer(images: ViewerImage[], index = 0): void {
  useImageViewerStore.getState().show(images, index);
}

// Lazy: its menus pull the Library into the startup bundle.
const ImageViewerDialog = lazy(() => import("@/components/image-viewer-dialog"));

export function ImageViewer() {
  const images = useImageViewerStore((state) => state.images);
  const index = useImageViewerStore((state) => state.index);
  const open = useImageViewerStore((state) => state.open);
  const [mounted, setMounted] = useState(open);
  if (open && !mounted) setMounted(true);
  const [last, setLast] = useState({ images, index });
  if (open && (last.images !== images || last.index !== index)) setLast({ images, index });
  if (!mounted) return null;
  return (
    <Suspense fallback={null}>
      <ImageViewerDialog {...(open ? { images, index } : last)} open={open} />
    </Suspense>
  );
}
