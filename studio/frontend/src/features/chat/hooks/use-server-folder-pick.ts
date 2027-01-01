// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { getProjectFolderAccess } from "../api/chat-api";

let serverPickAllowed: Promise<boolean> | null = null;

/** Whether Studio runs on this computer alone, so its own folder browser may name a path. */
export function useServerFolderPick(enabled: boolean): boolean {
  const [allowed, setAllowed] = useState(false);
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    serverPickAllowed ??= getProjectFolderAccess().then(
      (access) => access.serverPath,
      () => {
        serverPickAllowed = null;
        return false;
      },
    );
    void serverPickAllowed.then((value) => {
      if (live) setAllowed(value);
    });
    return () => {
      live = false;
    };
  }, [enabled]);
  return enabled && allowed;
}
