// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

export const useVoicesPage = create<{
  open: boolean;
  adding: boolean;
}>(() => ({ open: false, adding: false }));

export const showVoices = (open = true) =>
  useVoicesPage.setState({ open, adding: false });
export const addOwnVoice = () =>
  useVoicesPage.setState({ open: true, adding: true });
