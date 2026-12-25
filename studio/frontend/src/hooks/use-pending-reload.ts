// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";

import { type LoadSettings, reloadChanges } from "@/lib/pending-reload";

export function usePendingReload({
  loaded,
  loading,
  build,
  settings,
  engaged,
}: {
  loaded: boolean;
  loading: boolean;
  build: string;
  settings: LoadSettings;
  /** What the loaded build runs with, where the status reports it. */
  engaged?: LoadSettings;
}): boolean {
  const [applied, setApplied] = useState<{ build: string; settings: LoadSettings } | null>(null);
  const latest = useRef(settings);
  useEffect(() => {
    latest.current = settings;
  });
  const known = applied !== null && applied.build === build;
  useEffect(() => {
    if (!loaded || loading) {
      setApplied(null);
      return;
    }
    if (known) return;
    // After this commit: a finished load first puts the settings it ran with back into the controls.
    const timer = setTimeout(() => setApplied({ build, settings: latest.current }), 0);
    return () => clearTimeout(timer);
  }, [build, known, loaded, loading]);
  return loaded && !loading && known && reloadChanges(applied.settings, settings, engaged);
}
