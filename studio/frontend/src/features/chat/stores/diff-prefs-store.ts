// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { persist } from "zustand/middleware";

type DiffPrefs = {
  split: boolean;
  wrap: boolean;
  hideWhitespace: boolean;
  fileList: boolean;
  everyBranch: boolean;
};

export const useDiffPrefsStore = create<DiffPrefs>()(
  persist(
    (): DiffPrefs => ({
      split: false,
      wrap: true,
      hideWhitespace: false,
      fileList: false,
      everyBranch: false,
    }),
    { name: "unsloth_diff_view", version: 1 },
  ),
);
