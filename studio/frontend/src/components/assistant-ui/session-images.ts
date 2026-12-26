// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, useEffect, useRef } from "react";

import { completeProgressiveMounts } from "@/components/assistant-ui/progressive-messages";
import { type ViewerImage, openImageViewer, useImageViewerStore } from "@/components/image-viewer";

const SESSION = ".aui-thread-root";

const shown = new Map<RefObject<Element | null>, () => readonly ViewerImage[]>();

export function useSessionImages(ref: RefObject<Element | null>, images: readonly ViewerImage[]): void {
  const latest = useRef(images);
  useEffect(() => {
    latest.current = images;
  });
  useEffect(() => {
    shown.set(ref, () => latest.current);
    return () => {
      shown.delete(ref);
    };
  }, [ref]);
}

function sessionImages(session: Element): ViewerImage[] {
  return [...shown]
    .flatMap(([ref, images]) =>
      ref.current && session.contains(ref.current) ? [{ element: ref.current, images: images() }] : [],
    )
    .sort((a, b) =>
      a.element.compareDocumentPosition(b.element) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1,
    )
    .flatMap((entry) => entry.images);
}

export function withOwnImages(session: readonly ViewerImage[], own: readonly ViewerImage[]): ViewerImage[] {
  const mine = new Set(own.map((image) => image.key));
  const listed = [...new Map(session.map((image) => [image.key, image])).values()];
  const at = listed.findIndex((image) => mine.has(image.key));
  const others = listed.filter((image) => !mine.has(image.key));
  return at < 0 ? [...others, ...own] : [...others.slice(0, at), ...own, ...others.slice(at)];
}

export function openSessionImage(from: Element, own: readonly ViewerImage[], index = 0): void {
  const session = from.closest(SESSION);
  const opened = own[index];
  if (!session || !opened) {
    openImageViewer([...own], index);
    return;
  }
  const list = () => withOwnImages(sessionImages(session), own);
  const images = list();
  openImageViewer(images, images.findIndex((image) => image.key === opened.key));
  const waiting = new AbortController();
  const stop = useImageViewerStore.subscribe((state) => {
    if (!state.open) waiting.abort();
  });
  void completeProgressiveMounts((viewport) => viewport !== null && session.contains(viewport), waiting.signal)
    .then(() => {
      if (waiting.signal.aborted) return;
      const all = list();
      if (all.length > useImageViewerStore.getState().images.length) useImageViewerStore.getState().extend(all);
    })
    .finally(stop);
}
