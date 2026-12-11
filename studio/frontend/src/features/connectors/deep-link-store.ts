// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

interface ConnectorsDeepLink {
  serverId: string | null;
  signIn: boolean;
  request: (serverId: string, signIn?: boolean) => void;
  consume: () => { serverId: string | null; signIn: boolean };
}

export const useConnectorsDeepLink = create<ConnectorsDeepLink>((set, get) => ({
  serverId: null,
  signIn: false,
  request: (serverId, signIn = false) => set({ serverId, signIn }),
  consume: () => {
    const { serverId, signIn } = get();
    set({ serverId: null, signIn: false });
    return { serverId, signIn };
  },
}));
