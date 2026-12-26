// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

interface ProjectSettingsDialogState {
  projectId: string | null;
  showFolder: boolean;
}

export const useProjectSettingsDialogStore = create<ProjectSettingsDialogState>(() => ({
  projectId: null,
  showFolder: false,
}));

export function openProjectSettings(projectId: string, showFolder = false): void {
  useProjectSettingsDialogStore.setState({ projectId, showFolder });
}

export function closeProjectSettings(): void {
  useProjectSettingsDialogStore.setState({ projectId: null, showFolder: false });
}
