// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { FindTextIndex } from "@/features/find-in-page/lib/find-text-index";
import { useEffect } from "react";

/** What a search needs from a viewer that draws only the part of its file on screen. */
export type FileText = {
  /** The parsed file. A viewer remounted by a zoom has the same one. */
  file: object;
  container: () => Element | null;
  /** Gives `visit` every page, slide or cell with text, in order. */
  read: (visit: (item: string, text: string) => void, signal: AbortSignal) => Promise<void>;
  /** The items drawn now. */
  drawn: () => [item: string, element: Element][];
  show: (item: string) => void;
  /** Whether an item is on screen or after it. */
  ahead: (item: string) => boolean;
  /** Reads an item's element, when its blocks are not its line breaks. */
  index?: (element: Element) => FindTextIndex;
};

const texts = new Set<FileText>();
const listeners = new Set<() => void>();

export function useFileText(text: FileText | null): void {
  useEffect(() => {
    if (!text) return;
    texts.add(text);
    for (const listener of listeners) listener();
    return () => {
      texts.delete(text);
    };
  }, [text]);
}

/** The text of the viewer shown in `root`, if it is one of these. */
export const fileTextIn = (root: Element): FileText | undefined =>
  [...texts].find((text) => {
    const container = text.container();
    return container !== null && root.contains(container);
  });

export function onFileText(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** Lets the page breathe during a long read; false once `signal` ends it. */
export async function pause(signal: AbortSignal): Promise<boolean> {
  await new Promise((resolve) => setTimeout(resolve, 0));
  return !signal.aborted;
}
