// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, useMemo, useSyncExternalStore } from "react";

import { MediaViewerPlaceContext } from "@/components/media-viewer-place";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";

import { viewerPlace } from "./viewer-place-math";

const onResize = (changed: () => void) => {
  window.addEventListener("resize", changed);
  return () => window.removeEventListener("resize", changed);
};
const windowWidth = () => window.innerWidth;

export function ViewerPlace({ children }: { children: ReactNode }) {
  const width = useSyncExternalStore(onResize, windowWidth);
  const scale = useUiSpaceScale();
  const place = useMemo(() => viewerPlace(width, scale), [width, scale]);
  return (
    <MediaViewerPlaceContext.Provider value={place}>
      {children}
    </MediaViewerPlaceContext.Provider>
  );
}
