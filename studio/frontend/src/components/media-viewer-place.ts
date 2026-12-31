// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type RefObject, createContext } from "react";

import type { ToolSource } from "@/features/images/lib/tool-source";

export interface ViewerEditDraft {
  prompt: string;
  references?: string[];
  current: () => boolean;
  prepare?: (source: Blob) => Promise<NonNullable<ToolSource["viewerEdit"]>>;
}

export const ViewerDraft = createContext<RefObject<ViewerEditDraft | null> | null>(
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
