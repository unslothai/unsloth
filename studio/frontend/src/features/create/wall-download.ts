// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext } from "react";

import type { downloadLibraryItems } from "@/features/library/actions";

// A page can customize downloads in the wall, filmstrip and viewer.
export const WallDownload = createContext<typeof downloadLibraryItems | undefined>(undefined);
