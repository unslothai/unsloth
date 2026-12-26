// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

/** A file picked from the prompt bar, on its way to the card of the tool it opens. */
export const useAddedRecording = create<{
  pending: { card: string; file: File } | null;
}>(() => ({ pending: null }));
