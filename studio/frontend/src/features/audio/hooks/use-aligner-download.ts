// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef } from "react";

import { useStagedDownload } from "@/features/hub/download-manager";
import { toast } from "@/lib/toast";

import {
  alignerDownloadEntry,
  type SttCapabilities,
} from "../transcribe-capabilities";

export function useAlignerDownload(
  caps: SttCapabilities | null,
  refreshCaps: () => void,
  timestamps: boolean,
) {
  const pendingRun = useRef<(() => void) | null>(null);
  useEffect(() => {
    // Turning the times off drops the waiting run, not the download.
    if (!timestamps) pendingRun.current = null;
  }, [timestamps]);
  const { stage, staging } = useStagedDownload({
    scopeId: "audio-aligner",
    onReady: () => {
      const run = pendingRun.current;
      pendingRun.current = null;
      refreshCaps();
      run?.();
    },
    onReset: () => {
      pendingRun.current = null;
    },
    onCancelled: () => {
      if (!pendingRun.current) return;
      pendingRun.current = null;
      toast.info("Transcription not started", {
        description:
          "Times for subtitles needs one more download. Press Transcribe to get it, or turn that setting off.",
      });
    },
  });
  const runWithAligner = useCallback(
    (timestamps: boolean, run: () => void) => {
      const entry = alignerDownloadEntry(caps, timestamps);
      if (!entry) {
        pendingRun.current = null;
        run();
        return;
      }
      pendingRun.current = run;
      stage([entry]);
    },
    [caps, stage],
  );
  return { runWithAligner, staging };
}
