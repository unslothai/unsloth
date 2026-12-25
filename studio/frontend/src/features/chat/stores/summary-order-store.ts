// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { type SummarySectionId, summaryOrder } from "../lib/chat-summary";

const KEY = "unsloth_chat_summary_order";

function saved(): SummarySectionId[] {
  try {
    return summaryOrder(JSON.parse(window.localStorage.getItem(KEY) ?? "[]"));
  } catch {
    return summaryOrder([]);
  }
}

export const useSummaryOrder = create<{ order: SummarySectionId[] }>(() => ({
  order: saved(),
}));

export function setSummaryOrder(order: SummarySectionId[]): void {
  useSummaryOrder.setState({ order });
  try {
    window.localStorage.setItem(KEY, JSON.stringify(order));
  } catch {
    // Blocked storage: the order lasts until the page reloads.
  }
}
