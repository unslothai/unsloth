// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { pdfjs } from "react-pdf";
import { sendsPixels } from "./pdf-pictures";

export type PdfWorker = {
  worker: InstanceType<typeof pdfjs.PDFWorker>;
  loaded: Set<{ destroy(): Promise<void> }>;
  options: { isOffscreenCanvasSupported?: false };
};

export function usePdfWorker(enabled: boolean): PdfWorker | null {
  const [state, setState] = useState<PdfWorker | null>(null);
  useEffect(() => {
    if (!enabled) return;
    const pixels = sendsPixels();
    const port = pixels
      ? new Worker(new URL("./pdf-pixels.worker.ts", import.meta.url), { type: "module" })
      : new Worker(pdfjs.GlobalWorkerOptions.workerSrc, { type: "module" });
    const next: PdfWorker = {
      worker: pdfjs.PDFWorker.create({ port }),
      loaded: new Set(),
      options: pixels ? { isOffscreenCanvasSupported: false } : {},
    };
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setState(next);
    return () => {
      setState(null);
      void Promise.allSettled(
        [...next.loaded].map((doc) => doc.destroy()),
      ).then(() => {
        next.worker.destroy();
        port.terminate();
      });
    };
  }, [enabled]);
  return state;
}
