// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// eslint-disable-next-line no-restricted-imports
import { getStoredChatThread, updateStoredChatThread } from "@/features/chat/utils/chat-history-storage";
import type { Character, ChatScene } from "./types";

export function castTitle(names: readonly string[]): string {
  if (names.length === 0) return "Character chat";
  if (names.length === 1) return names[0];
  return `${names.slice(0, -1).join(", ")} & ${names[names.length - 1]}`;
}

export function castNames(scene: ChatScene | null | undefined, characters: Record<string, Character>): string[] | null {
  if (!scene) return null;
  const names = [...scene.cast].sort((a, b) => a.position - b.position).map((m) => characters[m.characterId]?.name);
  return names.every((name): name is string => typeof name === "string") ? names : null;
}

/** Still named after its cast, and due a title from its topic. Roleplay keeps the names unless Auto-title is on. */
export function awaitsTopicTitle(
  title: string | undefined,
  scene: ChatScene | null | undefined,
  characters: Record<string, Character>,
  autoTitle: boolean,
): boolean {
  const names = castNames(scene, characters);
  if (!scene || !names?.length || title !== castTitle(names)) return false;
  return autoTitle || (names.length === 1 && Boolean(characters[scene.cast[0].characterId].assistant));
}

export async function retitleForCast(threadId: string, before: string[] | null, after: string[] | null): Promise<void> {
  if (!before || !after) return;
  const previous = castTitle(before);
  const next = castTitle(after);
  if (previous === next) return;
  const thread = await getStoredChatThread(threadId);
  if (thread?.title !== previous) return;
  await updateStoredChatThread(threadId, { title: next });
}
