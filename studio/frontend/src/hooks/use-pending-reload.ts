// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef, useState } from "react";

export function usePendingReload({
  loaded,
  loading,
  build,
  settings,
}: {
  loaded: boolean;
  loading: boolean;
  build: string;
  settings: string;
}): boolean {
  const [applied, setApplied] = useState<{ build: string; settings: string } | null>(null);
  const latest = useRef(settings);
  useEffect(() => {
    latest.current = settings;
  }, [settings]);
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
  return loaded && !loading && known && applied.settings !== settings;
}
