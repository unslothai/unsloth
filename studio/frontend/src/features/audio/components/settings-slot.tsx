// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, createContext, useContext } from "react";
import { createPortal } from "react-dom";

export const SettingsSlot = createContext<HTMLElement | null>(null);

export function InSettings({ children }: { children: ReactNode }) {
  const slot = useContext(SettingsSlot);
  return slot ? createPortal(children, slot) : null;
}
