// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ScenePatch, TemporaryCharacterChat } from "./api";
import { DEFAULT_NOTE_DEPTH } from "./prompt/defaults.ts";
import type { ChatScene, SceneSettings } from "./types";

// MAX_CAST in backend/storage/characters_db.py: a larger cast could not be saved later.
const MAX_CAST = 16;

// Handed from the start action to the new chat's view, which has no thread id until it opens.
let waiting: { nonce: string; chat: TemporaryCharacterChat } | null = null;

export function queueTemporaryCharacterChat(nonce: string, chat: TemporaryCharacterChat): void {
  waiting = { nonce, chat };
}

export function takeTemporaryCharacterChat(nonce: string): TemporaryCharacterChat | null {
  if (waiting?.nonce !== nonce) return null;
  const { chat } = waiting;
  waiting = null;
  return chat;
}

function mergeSettings(stored: SceneSettings, patch: NonNullable<ScenePatch["settings"]>): SceneSettings {
  const merged: Record<string, unknown> = { ...stored };
  for (const [key, value] of Object.entries(patch)) {
    if (value === undefined) continue;
    if (value === null) delete merged[key];
    else if (typeof value === "object") merged[key] = { ...(merged[key] as object | undefined), ...value };
    else merged[key] = value;
  }
  return merged as SceneSettings;
}

/** One scene edit on an unsaved chat; the same rules as update_chat_scene in backend/storage/characters_db.py. */
export function applyScenePatch(scene: ChatScene, patch: ScenePatch): ChatScene {
  const cast = new Map(
    [...scene.cast].sort((a, b) => a.position - b.position).map((m) => [m.characterId, m.muted]),
  );
  for (const id of patch.remove ?? []) cast.delete(id);
  for (const id of patch.add ?? []) if (!cast.has(id)) cast.set(id, false);
  if (cast.size > MAX_CAST) throw new Error(`A chat can have up to ${MAX_CAST} characters.`);
  for (const [id, muted] of Object.entries(patch.mute ?? {})) if (cast.has(id)) cast.set(id, muted);
  return {
    threadId: scene.threadId,
    personaId: patch.personaId === undefined ? scene.personaId : patch.personaId,
    settings: patch.settings ? mergeSettings(scene.settings, patch.settings) : scene.settings,
    cast: [...cast].map(([characterId, muted], position) => ({
      characterId,
      position,
      muted: cast.size > 1 && muted,
    })),
  };
}

/** The edit that makes the stored scene match this one; `stored` is what a save that failed later left behind.
 *  Removals apply first, so a member in both lists is put back in this scene's order. */
export function scenePatchOf(scene: ChatScene, stored: ChatScene | null = null): ScenePatch {
  const { authorsNote } = scene.settings;
  return {
    add: scene.cast.map((m) => m.characterId),
    remove: stored?.cast.map((m) => m.characterId),
    mute: Object.fromEntries(scene.cast.map((m) => [m.characterId, m.muted])),
    personaId: scene.personaId,
    settings: {
      ...Object.fromEntries(Object.keys(stored?.settings ?? {}).map((key) => [key, null])),
      ...scene.settings,
      // The note merges field by field, so what the stored one also set is put back to its default.
      ...(stored?.settings.authorsNote && authorsNote && {
        authorsNote: { text: "", depth: DEFAULT_NOTE_DEPTH, ...authorsNote },
      }),
    },
  };
}
