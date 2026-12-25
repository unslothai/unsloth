// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth/session-events";
import { Suspense, lazy, useState } from "react";
import { create } from "zustand";

export type ViewerImage = {
  key: string;
  title: string;
  fileName: string | ((contentType: string) => string);
  load: () => Promise<Blob>;
  /** Shown as is when `load` fails, e.g. a remote image whose host doesn't allow CORS reads. */
  fallbackUrl?: string;
  source?: string;
  /** At fit size a click on the picture closes the viewer, as for a portrait; zoomed in, it stays. */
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
  /** Local and unsent: kept out of the reload snapshot, and not offered to a new chat. */
  unsent?: boolean;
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
  drop: (key: string) => void;
};

export const useImageViewerStore = create<ImageViewerState>((set, get) => ({
  images: [],
  index: 0,
  open: false,
  show: (images, index = 0) =>
    images.length > 0 &&
    set({
      images,
      index: Math.min(Math.max(index, 0), images.length - 1),
      open: true,
    }),
  // The body unmounts on close, so the images (and the blobs their loaders hold) can go too.
  close: () => set({ images: [], index: 0, open: false }),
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
    const listed = new Set(images.map((image) => image.key));
    for (const made of get().images) {
      const at = made.madeFrom && !listed.has(made.key) ? images.findIndex((image) => image.key === made.madeFrom) : -1;
      if (at >= 0) images = [...images.slice(0, at + 1), made, ...images.slice(at + 1)];
    }
    const index = images.findIndex((image) => image.key === shown?.key);
    // The same object, or it would load again.
    if (get().open && index >= 0) set({ images: images.map((image, at) => (at === index ? shown : image)), index });
  },
  add: (key, image) => {
    const { images, index, open } = get();
    const at = images.findIndex((other) => other.key === key);
    if (!open || at < 0) return;
    const show = at === index;
    set({
      images: [...images.slice(0, at + 1), { ...image, madeFrom: key }, ...images.slice(at + 1)],
      index: show ? at + 1 : at < index ? index + 1 : index,
    });
  },
  drop: (key) => {
    const { images, index, close } = get();
    const at = images.findIndex((image) => image.key === key);
    if (at < 0) return;
    const left = images.filter((image) => image.key !== key);
    if (left.length === 0) close();
    else set({ images: left, index: Math.min(at < index ? index - 1 : index, left.length - 1) });
  },
}));

// A sign-out leaves the app mounted: the viewer must not keep showing, or holding, the last account's images.
if (typeof window !== "undefined") {
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () =>
    useImageViewerStore.setState({ images: [], index: 0, open: false }),
  );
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
  // Kept while the closing animation runs.
  const [last, setLast] = useState({ images, index });
  if (open && (last.images !== images || last.index !== index)) setLast({ images, index });
  if (!mounted) return null;
  return (
    <Suspense fallback={null}>
      <ImageViewerDialog {...(open ? { images, index } : last)} open={open} />
    </Suspense>
  );
}
