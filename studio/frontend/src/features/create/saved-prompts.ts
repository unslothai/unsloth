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
import { fullPrompt } from "@/features/library/api";
import { audioWorkflow } from "@/features/library/audio-items";
import { toast } from "@/lib/toast";

import { nameFor, savedAs } from "./saved-prompt-list";
import { wallMedia } from "./wall-items";

interface SavedPrompts {
  entries: readonly PromptEntry[];
  loaded: boolean;
  load: () => Promise<void>;
  save: (text: string, kind: PromptKind, item?: LibraryItem) => Promise<boolean>;
  remove: (entry: PromptEntry) => Promise<void>;
}

let session = 0;
let turn = 0;
// A list read while a write is in flight may lack that write.
const writes = new Set<Promise<unknown>>();

function write<T>(run: () => Promise<T>): Promise<T> {
  turn += 1;
  const running = run().finally(() => writes.delete(running));
  writes.add(running);
  return running;
}

const failed = (what: string, error: unknown) =>
  toast.error(what, {
    description: error instanceof Error ? error.message : undefined,
  });

export const useSavedPrompts = create<SavedPrompts>((set, get) => {
  const put = async (entry: PromptEntry) => {
    const asked = session;
    set({ entries: [entry, ...get().entries] });
    try {
      const saved = await write(() => savePromptEntry(entry));
      if (asked !== session) return false;
      if (saved.promptKey)
        set({ entries: get().entries.map((row) => row === entry ? saved : row) });
      return true;
    } catch (error) {
      if (asked !== session) return false;
      set({ entries: get().entries.filter(({ id }) => id !== entry.id) });
      failed("Could not save the prompt", error);
      return false;
    }
  };
  return {
    entries: [],
    loaded: false,
    load: async () => {
      const asked = session;
      try {
        let entries: PromptEntry[];
        let read: number;
        do {
          await Promise.allSettled(writes);
          if (asked !== session) return;
          read = turn;
          entries = await listPromptEntries();
        } while (read !== turn);
        if (asked === session) set({ entries, loaded: true });
      } catch {
      }
    },
    save: async (listed, kind, item) => {
      const asked = session;
      let text = listed;
      try {
        if (item?.media?.promptCut) text = await fullPrompt(item);
      } catch (error) {
        if (asked === session) failed("Could not save the prompt", error);
        return false;
      }
      if (asked !== session) return false;
      if (item && savedAs(get().entries, text)) {
        toast("Already in your saved prompts");
        return false;
      }
      const now = Date.now();
      return put({
        id: crypto.randomUUID().replace(/-/g, "").slice(0, 12),
        name: nameFor(text),
        text: text.trim(),
        createdAt: now,
        updatedAt: now,
        kind,
        itemId: item?.id ?? null,
        promptKey: item?.media?.promptKey,
      });
    },
    remove: async (entry) => {
      const asked = session;
      set({ entries: get().entries.filter(({ id }) => id !== entry.id) });
      try {
        await write(() => deletePromptEntry(entry.id));
      } catch (error) {
        if (asked !== session) return;
        set({ entries: [entry, ...get().entries] });
        failed("Could not remove the prompt", error);
        return;
      }
      if (asked !== session) return;
      toast("Saved prompt removed", {
        action: { label: "Undo", onClick: () => { if (asked === session) void put(entry); } },
      });
    },
  };
});

if (typeof window !== "undefined")
  window.addEventListener(AUTH_SESSION_CLEARED_EVENT, () => {
    session += 1;
    useSavedPrompts.setState({ entries: [], loaded: false });
  });

export function useSavedPrompt(text: string, item?: LibraryItem, savedEntry?: PromptEntry) {
  // Two named prompts can have the same words. Only the Saved row knows which one to remove.
  const entry = useSavedPrompts((s) => savedEntry ?? savedAs(s.entries, text, item));
  return {
    saved: entry !== undefined,
    toggle: (kind: PromptKind) =>
      entry
        ? useSavedPrompts.getState().remove(entry)
        : useSavedPrompts.getState().save(text, kind, item),
  };
}

export function promptKindOf(item: LibraryItem): PromptKind | null {
  if (!item.media?.prompt?.trim() || item.media.joined) return null;
  const media = wallMedia(item.id);
  if (media !== "audio") return media;
  const tool = audioWorkflow(item)?.id;
  return tool === "speak" || tool === "clone" ? "audio" : null;
}

export async function savePromptOf(item: LibraryItem) {
  const text = item.media?.prompt?.trim();
  const kind = promptKindOf(item);
  if (!text || !kind) return;
  const asked = session;
  const store = useSavedPrompts.getState();
  if (!store.loaded) await store.load();
  if (asked !== session) return;
  if (await store.save(text, kind, item) && asked === session)
    toast("Prompt saved", { description: "Find it in Ideas, under Saved." });
}
