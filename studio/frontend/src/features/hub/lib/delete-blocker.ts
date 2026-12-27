// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export function deleteBlocker(state: {
  inUse: boolean;
  downloading: boolean;
  loading: boolean;
}): string | null {
  if (state.downloading) return "Cancel the download first";
  if (state.loading) return "Wait for the model to load";
  if (state.inUse) return "Unload the model first";
  return null;
}
