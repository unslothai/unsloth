// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useLayoutEffect, useMemo, useState } from "react";

import { MediaViewerPlaceContext } from "@/components/media-viewer-place";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";

import { viewerPlace } from "./viewer-place-math";

export function ViewerPlace({
  open,
  children,
}: { open: boolean; children: ReactNode }) {
  const [width, setWidth] = useState(() => window.innerWidth);
  const scale = useUiSpaceScale();
  useLayoutEffect(() => {
    if (!open) {
      return;
    }
    const measure = () => setWidth(window.innerWidth);
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [open]);
  const place = useMemo(
    () => (open ? viewerPlace(width, scale) : null),
    [open, width, scale],
  );
  return (
    <MediaViewerPlaceContext.Provider value={place}>
      {children}
    </MediaViewerPlaceContext.Provider>
  );
}
