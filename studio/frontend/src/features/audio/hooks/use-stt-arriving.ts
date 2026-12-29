// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import { useDownloadManagerStore } from "@/features/hub/download-manager/download-manager-state";

export function useSttArriving(onSettled: () => void): boolean {
  const arriving = useDownloadManagerStore((state) =>
    Object.values(state.jobs).some(
      ({ key, external, state: now }) =>
        external && key.startsWith("stt:") && (now === "running" || now === "cancelling"),
    ),
  );
  const settled = useRef(onSettled);
  settled.current = onSettled;
  const was = useRef(arriving);
  useEffect(() => {
    if (was.current && !arriving) settled.current();
    was.current = arriving;
  }, [arriving]);
  return arriving;
}
