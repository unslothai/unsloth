// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";

export interface MediaViewerPlace {
  left: number;
  right: number;
  middle: number;
  rail: number;
  /** Above the prompt where that reaches under them, else 0. */
  railBottom: number;
  bar: { left: number; width: number; bottom: number };
}

export const MediaViewerPlaceContext = createContext<MediaViewerPlace | null>(
  null,
);
