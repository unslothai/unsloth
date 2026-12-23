// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ComponentType, createContext } from "react";

export const NewTabSearchContext = createContext<ComponentType<{
  tabId: string;
}> | null>(null);
