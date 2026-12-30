// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, createContext } from "react";

export const ViewerEditPrompt = createContext<RefObject<string | null> | null>(
  null,
);

export interface MediaViewerPlace {
  side: number;
  rail: number;
  arrow: number;
  bar: { left: number; width: number; bottom: number };
}

export const MediaViewerPlaceContext = createContext<MediaViewerPlace | null>(
  null,
);
