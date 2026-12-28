// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import { pickLabel } from "../page-models";

export interface GettingReady {
  id: string | null;
  since: number;
  opening: boolean;
  downloading: boolean;
  line: string;
  onStop: (() => void) | null;
}

const GAP_MS = 700;

export function useGettingReady({
  loading,
  download,
  onStop,
  onStopOpening = null,
}: {
  loading: boolean;
  download: string | null;
  onStop: () => void;
  onStopOpening?: (() => void) | null;
}): [
  GettingReady | null,
  (id: string, work: Promise<unknown>) => void,
  /** Nothing is on its way any more. */
  () => void,
] {
  const [start, setStart] = useState<{ id: string | null; since: number } | null>(null);
  const [asking, setAsking] = useState(0);
  const going = asking > 0 || loading || download !== null;
  const opened = useRef(false);
  if (loading) opened.current = true;
  useEffect(() => {
    if (going) {
      setStart((now) => now ?? { id: null, since: Date.now() });
      return;
    }
    const timer = setTimeout(
      () => {
        opened.current = false;
        setStart(null);
      },
      opened.current ? 0 : GAP_MS,
    );
    return () => clearTimeout(timer);
  }, [going]);
  const begin = useCallback((id: string, work: Promise<unknown>) => {
    setStart({ id, since: Date.now() });
    setAsking((n) => n + 1);
    const done = () => setAsking((n) => n - 1);
    void work.then(done, done);
  }, []);
  const drop = useCallback(() => setStart(null), []);
  if (!start || (!going && opened.current)) return [null, begin, drop];
  return [
    {
      id: download ?? start.id,
      since: start.since,
      opening: loading,
      downloading: !loading && (download !== null || asking === 0),
      line: loading ? "Opening it. This takes a few seconds." : "Looking it up",
      onStop: loading ? onStopOpening : download ? onStop : null,
    },
    begin,
    drop,
  ];
}

export const modelLabel = (id: string | null) =>
  id ? pickLabel(id.split("/").pop() ?? id) : null;
