// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";
import {
  DEFAULT_PDF_EXPORT_PREFS,
  type PdfExportMessageRow,
  type PdfExportOptions,
  type PdfExportPrefs,
  normalizePdfExportPrefs,
} from "../utils/pdf-export-options.ts";

export type { PdfExportMessageRow };

type Resolver = (options: PdfExportOptions | null) => void;

// One at a time: a new request cancels any pending one so no promise leaks.
let pendingResolver: Resolver | null = null;

interface PdfExportDialogStore {
  prefs: PdfExportPrefs;
  open: boolean;
  /** Bumped per request, so an open dialog resets when a new export replaces it. */
  requestId: number;
  title: string;
  rows: PdfExportMessageRow[];
  hasThinking: boolean;
  hasModel: boolean;
  request: (args: {
    title: string;
    rows: PdfExportMessageRow[];
    hasThinking: boolean;
    hasModel: boolean;
  }) => Promise<PdfExportOptions | null>;
  resolve: (options: PdfExportOptions | null) => void;
}

export const usePdfExportDialogStore = create<PdfExportDialogStore>()(
  persist(
    (set) => ({
      prefs: DEFAULT_PDF_EXPORT_PREFS,
      open: false,
      requestId: 0,
      title: "",
      rows: [],
      hasThinking: false,
      hasModel: false,
      request: ({ title, rows, hasThinking, hasModel }) =>
        new Promise<PdfExportOptions | null>((resolve) => {
          pendingResolver?.(null);
          pendingResolver = resolve;
          set((state) => ({ open: true, requestId: state.requestId + 1, title, rows, hasThinking, hasModel }));
        }),
      resolve: (options) => {
        const resolver = pendingResolver;
        pendingResolver = null;
        set((state) => ({
          open: false,
          rows: [],
          prefs: options
            ? normalizePdfExportPrefs({
                branding: options.branding,
                modelName: options.modelName,
                thinking: options.thinking,
                scope: options.scope,
              })
            : state.prefs,
        }));
        resolver?.(options);
      },
    }),
    {
      name: "unsloth_chat_pdf_export_prefs",
      partialize: (state) => ({ prefs: state.prefs }),
      merge: (saved, current) => ({
        ...current,
        prefs: normalizePdfExportPrefs((saved as { prefs?: unknown } | undefined)?.prefs),
      }),
    },
  ),
);
