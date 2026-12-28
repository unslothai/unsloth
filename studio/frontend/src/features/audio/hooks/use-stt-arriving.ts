// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import { useDownloadManagerStore } from "@/features/hub/download-manager/download-manager-state";
import { downloadLine } from "../records/getting-ready";

export function useSttArriving(onSettled: () => void): string | null {
  const line = useDownloadManagerStore((state) => {
    const job = Object.values(state.jobs).find(
      ({ key, external, state: now }) =>
        external && key.startsWith("stt:") && (now === "running" || now === "cancelling"),
    );
    return job
      ? downloadLine({
          downloadedBytes: job.downloadedBytes,
          totalBytes: job.expectedBytes,
          etaSeconds: job.etaSeconds,
        })
      : null;
  });
  const arriving = line !== null;
  const settled = useRef(onSettled);
  settled.current = onSettled;
  const was = useRef(arriving);
  useEffect(() => {
    if (was.current && !arriving) settled.current();
    was.current = arriving;
  }, [arriving]);
  return line;
}
