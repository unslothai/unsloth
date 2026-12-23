// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext } from "react";

export const TraceExpandedContext = createContext(false);

export const useTraceExpanded = (): boolean => useContext(TraceExpandedContext);

export function useTraceVisibility<T extends string>(chosen: T): T | "expanded" {
  return useTraceExpanded() ? "expanded" : chosen;
}
