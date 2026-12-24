// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCharactersStore } from "./store";

/** Read live, so a change on the assistant's page also applies to its open chats. */
export function assistantMcpServerIds(threadId: string | null | undefined): string[] | undefined {
  if (!threadId) return undefined;
  const state = useCharactersStore.getState();
  const scene = state.scenes[threadId];
  if (!scene || scene.cast.length !== 1) return undefined;
  const assistant = state.characters[scene.cast[0].characterId]?.assistant;
  return assistant?.mcpTools && assistant.mcpServers ? assistant.mcpServers : undefined;
}
