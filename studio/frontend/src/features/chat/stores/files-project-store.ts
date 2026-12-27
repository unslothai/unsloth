// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";
import { refreshChatProjects } from "../hooks/use-chat-projects";

/** `turns` goes up when the side panel should read its files again. */
export const useFilesProject = create<{
  projectId: string | null;
  turns: number;
}>(() => ({ projectId: null, turns: 0 }));

export function rereadProject(): void {
  useFilesProject.setState((state) => ({ turns: state.turns + 1 }));
  refreshChatProjects();
}
