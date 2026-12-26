// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { authFetch } from "@/features/auth";
import { readLimitedBlob } from "@/lib/read-limited-blob";
import { type RefObject, useEffect, useRef, useState } from "react";
import { isLaterVersion } from "./sandbox-files";

export type SandboxImageState =
  | { status: "idle" }
  | { status: "loaded"; url: string; blob: Blob; later: boolean }
  | { status: "failed"; tooLarge?: boolean };

const IDLE: SandboxImageState = { status: "idle" };

/** Sandbox files need an auth header (bare src gets 401); `type` retypes video served as octet-stream. */
export function useSandboxImage<T extends Element = HTMLImageElement>(
  url: string | null,
  type?: string,
  maxBytes?: number,
): {
  ref: RefObject<T | null>;
  state: SandboxImageState;
} {
  const ref = useRef<T>(null);
  const [state, setState] = useState<{
    url: string | null;
    load: SandboxImageState;
    signal?: AbortSignal;
  }>({
    url,
    load: IDLE,
  });
  const [nearViewport, setNearViewport] = useState(
    () => typeof IntersectionObserver === "undefined",
  );

  useEffect(() => {
    if (nearViewport || !url) return;
    const element = ref.current;
    if (!element) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setNearViewport(true);
          observer.disconnect();
        }
      },
      { rootMargin: "200px" },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [nearViewport, url]);

  useEffect(() => {
    if (!url || !nearViewport) return;
    const controller = new AbortController();
    let objectUrl: string | null = null;

    authFetch(url, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`);
        }
        const fetched = await readLimitedBlob(response, maxBytes);
        if (controller.signal.aborted) {
          return;
        }
        if (!fetched) {
          setState({
            url,
            load: { status: "failed", tooLarge: true },
            signal: controller.signal,
          });
          return;
        }
        const blob = type ? new Blob([fetched], { type }) : fetched;
        objectUrl = URL.createObjectURL(blob);
        setState({
          url,
          load: { status: "loaded", url: objectUrl, blob, later: isLaterVersion(response) },
          signal: controller.signal,
        });
      })
      .catch(() => {
        if (!controller.signal.aborted)
          setState({
            url,
            load: { status: "failed" },
            signal: controller.signal,
          });
      });

    return () => {
      controller.abort();
      // Revoke even if aborted, or it leaks.
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [url, nearViewport, type, maxBytes]);

  // Never reuse an aborted fetch's result.
  return {
    ref,
    state: state.url === url && !state.signal?.aborted ? state.load : IDLE,
  };
}
