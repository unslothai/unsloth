// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import type { UsageSearch } from "./usage-report";

interface UsageDialogState {
  open: boolean;
  search: UsageSearch;
}

export const useUsageDialogStore = create<UsageDialogState>(() => ({
  open: false,
  search: {},
}));

export function openUsage(search: UsageSearch = {}): void {
  useUsageDialogStore.setState({ open: true, search });
}

export function closeUsage(): void {
  useUsageDialogStore.setState({ open: false });
}
