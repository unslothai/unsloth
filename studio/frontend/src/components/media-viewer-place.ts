// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";

/** Where a page wants an opened picture's parts, in window pixels, so nothing changes sides when it opens. */
export interface MediaViewerPlace {
  /** The room for the picture, from the window's left and right edge. */
  left: number;
  right: number;
  pageLeft: number;
  /** The thumbnails stand on the right, this far from the window's edge. */
  rail: number;
  /** The prompt for edits. */
  bar: { left: number; width: number; bottom: number };
}

export const MediaViewerPlaceContext = createContext<MediaViewerPlace | null>(
  null,
);
