// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { useEffect, useState } from "react";
import { type DesktopAppVersion, loadDesktopAppVersion } from "./desktop-app-version";

// The browser has no desktop app version.
export function useDesktopAppVersion(): DesktopAppVersion | undefined {
  const [version, setVersion] = useState<DesktopAppVersion>({ status: "loading" });

  useEffect(() => {
    if (!isTauri) return;
    let canceled = false;
    void loadDesktopAppVersion().then((next) => {
      if (!canceled) {
        setVersion(
          next === null ? { status: "unavailable" } : { status: "ready", version: next },
        );
      }
    });
    return () => {
      canceled = true;
    };
  }, []);

  return isTauri ? version : undefined;
}
