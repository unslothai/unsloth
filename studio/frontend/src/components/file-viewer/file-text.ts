// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { FindTextIndex } from "@/features/find-in-page/lib/find-text-index";
import { useEffect } from "react";

export type FileText = {
  file: object;
  container: () => Element | null;
  read: (visit: (item: string, text: string) => void, signal: AbortSignal) => Promise<void>;
  drawn: () => [item: string, element: Element][];
  show: (item: string) => void;
  ahead: (item: string) => boolean;
  cell?: (sheet: string, row: number | null, column: string | null) => string;
  cellsText?: (sheet: string, rows: [number, number] | null, columns: [string, string] | null) => string;
  cut?: boolean;
  index?: (element: Element) => FindTextIndex;
};

const texts = new Set<FileText>();
const listeners = new Set<() => void>();

export function useFileText(text: FileText | null): void {
  useEffect(() => {
    if (!text) return;
    texts.add(text);
    fileTextChanged();
    return () => {
      texts.delete(text);
    };
  }, [text]);
}

export const fileTextIn = (root: Element): FileText | undefined =>
  [...texts].find((text) => {
    const container = text.container();
    return container !== null && root.contains(container);
  });

export function fileTextChanged(): void {
  for (const listener of listeners) listener();
}

export function onFileText(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export async function pause(signal?: AbortSignal): Promise<boolean> {
  // A timer would wait a second in a hidden tab.
  await new Promise<void>((resolve) => {
    const { port1, port2 } = new MessageChannel();
    port1.onmessage = () => {
      port1.close();
      resolve();
    };
    port2.postMessage(null);
  });
  return !signal?.aborted;
}
