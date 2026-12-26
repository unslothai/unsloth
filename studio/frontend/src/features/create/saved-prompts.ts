// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import { AUTH_SESSION_CLEARED_EVENT } from "@/features/auth";
import {
  type PromptEntry,
  type PromptKind,
  deletePromptEntry,
  listPromptEntries,
  savePromptEntry,
} from "@/features/chat/api/prompts-api";
import type { LibraryItem } from "@/features/library";
import { audioWorkflow } from "@/features/library/audio-items";
import { toast } from "@/lib/toast";

import { nameFor, savedAs } from "./saved-prompt-list";
import { wallMedia } from "./wall-items";

interface SavedPrompts {
  entries: readonly PromptEntry[];
  loaded: boolean;
  load: () => Promise<void>;
  save: (text: string, kind: PromptKind, itemId?: string) => Promise<boolean>;
  remove: (entry: PromptEntry) => Promise<void>;
}

// Bumped by every change and on sign-out, so a list asked for before one never lands after it.
let turn = 0;

const failed = (what: string, error: unknown) =>
  toast.error(what, {
    description: error instanceof Error ? error.message : undefined,
  });

/** The prompts Chat keeps, with what each one makes. */
export const useSavedPrompts = create<SavedPrompts>((set, get) => {
  const put = async (entry: PromptEntry) => {
    turn += 1;
    set({ entries: [entry, ...get().entries] });
    try {
      await savePromptEntry(entry);
      return true;
    } catch (error) {
      set({ entries: get().entries.filter(({ id }) => id !== entry.id) });
      failed("Could not save the prompt", error);
      return false;
    }
  };
  return {
    entries: [],
    loaded: false,
    load: async () => {
      const asked = turn;
      try {
        const entries = await listPromptEntries();
        if (asked === turn) set({ entries, loaded: true });
      } catch {
        // What was there stays; opening the list asks again.
      }
    },
    save: (text, kind, itemId) => {
      const now = Date.now();
      return put({
        id: crypto.randomUUID().replace(/-/g, "").slice(0, 12),
        name: nameFor(text),
        text: text.trim(),
        createdAt: now,
        updatedAt: now,
        kind,
        itemId: itemId ?? null,
      });
    },
    remove: async (entry) => {
      turn += 1;
      set({ entries: get().entries.filter(({ id }) => id !== entry.id) });
      try {
        await deletePromptEntry(entry.id);
      } catch (error) {
        set({ entries: [entry, ...get().entries] });
        failed("Could not remove the prompt", error);
        return;
      }
      toast("Saved prompt removed", {
        action: { label: "Undo", onClick: () => void put(entry) },
      });
    },
  };
});

if (typeof window !== "undefined")
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    turn += 1;
    useSavedPrompts.setState({ entries: [], loaded: false });
  });

/** What a prompt is saved as, and a way to change that. */
export function useSavedPrompt(text: string) {
  const entry = useSavedPrompts((s) => savedAs(s.entries, text));
  return {
    saved: entry !== undefined,
    toggle: (kind: PromptKind, itemId?: string) =>
      entry
        ? useSavedPrompts.getState().remove(entry)
        : useSavedPrompts.getState().save(text, kind, itemId),
  };
}

/** What a result's prompt makes; null where it is not one to type again. A song's may be its lyrics. */
export function promptKindOf(item: LibraryItem): PromptKind | null {
  if (!item.media?.prompt?.trim()) return null;
  const media = wallMedia(item.id);
  if (media !== "audio") return media;
  const tool = audioWorkflow(item)?.id;
  return tool === "speak" || tool === "clone" ? "audio" : null;
}

/** From a result's menu: the result stays with its prompt, as its picture. */
export async function savePromptOf(item: LibraryItem) {
  const text = item.media?.prompt?.trim();
  const kind = promptKindOf(item);
  if (!text || !kind) return;
  const store = useSavedPrompts.getState();
  if (!store.loaded) await store.load();
  if (savedAs(useSavedPrompts.getState().entries, text)) {
    toast("Already in your saved prompts");
    return;
  }
  if (await store.save(text, kind, item.id))
    toast("Prompt saved", { description: "Find it in Ideas, under Saved." });
}
