// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { splitVoiceRef } from "./voice-models.ts";

type VoiceSlotApi = {
  loadVoice(id: string): Promise<void>;
  unloadVoice(id: string): Promise<void>;
  voiceServing(id: string): Promise<boolean>;
  servedVoice?(): Promise<string | null>;
};

export type VoiceSlotOwnerDeps = {
  api: () => Promise<VoiceSlotApi>;
  pickedVoice: () => string;
  pickVoice?: (id: string) => void;
  hasChatModel: () => boolean;
  /** The chat model's own voice: a model that cannot speak hands over to the fallback. */
  chatModelVoice?: {
    is: (id: string) => boolean;
    fallback: string;
    busy: () => boolean;
    cannotSpeak: () => void;
  };
  voiceOff: () => boolean;
  setLoaded: (loaded: boolean) => void;
  setLoading: (loading: boolean) => void;
  onError: (error: unknown) => void;
};

export type VoiceSlotOwner = {
  ensure(): Promise<boolean>;
  ensureAfterPending(): Promise<boolean>;
  unloadOwn(): void;
  open(): void;
  close(): void;
  readonly loadedId: string | null;
  readonly pending: Promise<boolean> | null;
};

// Serialized across owners: a page that left can still be unloading the voice a new page adopts.
let slotTail: Promise<unknown> = Promise.resolve();
function serial<T>(op: () => Promise<T>): Promise<T> {
  const next = slotTail.then(op, op);
  slotTail = next.catch(() => {});
  return next;
}

export function createVoiceSlotOwner(deps: VoiceSlotOwnerDeps): VoiceSlotOwner {
  let loaded: string | null = null;
  let owned = false;
  let pending: Promise<boolean> | null = null;
  let closed = false;
  // Bumped whenever voice lets go, so a load in flight is dropped even if voice is back on by the time it settles.
  let epoch = 0;

  const unloadOwn = () => {
    const id = owned ? loaded : null;
    loaded = null;
    owned = false;
    epoch += 1;
    deps.setLoaded(false);
    if (id) {
      void serial(() =>
        deps.api().then(({ unloadVoice }) => unloadVoice(id)),
      ).catch(() => {});
    }
  };

  const ensure = (): Promise<boolean> => {
    if (pending) return pending;
    const start = epoch;
    const stale = () => closed || deps.voiceOff() || epoch !== start;
    const run = serial(async () => {
      let id = deps.pickedVoice();
      try {
        const { loadVoice, unloadVoice, voiceServing, servedVoice } =
          await deps.api();
        const chat = deps.chatModelVoice;
        if (chat?.is(id) && !(await voiceServing(id))) {
          if (stale() || chat.busy()) return false;
          id = chat.fallback;
          deps.pickVoice?.(id);
          chat.cannotSpeak();
        }
        const pick = splitVoiceRef(id);
        // The status names no file, so only this owner's own load vouches for a picked one.
        const otherFile =
          loaded !== id && (pick.variant !== "" || (loaded !== null && splitVoiceRef(loaded).id === pick.id));
        if (!otherFile && (await voiceServing(id))) {
          if (stale()) return false;
          if (owned && loaded && loaded !== id) {
            const previous = loaded;
            loaded = null;
            owned = false;
            await unloadVoice(previous).catch(() => {});
          }
          owned = owned && loaded === id;
          loaded = id;
          // A pick changed during the check: the new voice is not loaded yet.
          deps.setLoaded(deps.pickedVoice() === id);
          return true;
        }
        // A voice already serving becomes the pick instead of a second voice loading beside it.
        const served =
          loaded === null && deps.pickVoice ? await servedVoice?.() : null;
        if (served && served !== pick.id) {
          if (stale()) return false;
          loaded = served;
          owned = false;
          deps.pickVoice?.(served);
          deps.setLoaded(true);
          return true;
        }
        // Queued behind a load that voice off already undid: never start another.
        if (stale() || !deps.hasChatModel()) return false;
        deps.setLoaded(false);
        deps.setLoading(true);
        const previous = loaded;
        if (previous && previous !== id) {
          const mine = owned;
          loaded = null;
          owned = false;
          if (mine) await unloadVoice(previous).catch(() => {});
          if (stale()) return false;
        }
        await loadVoice(id);
        if (stale()) {
          await unloadVoice(id).catch(() => {});
          return false;
        }
        loaded = id;
        owned = true;
        deps.setLoaded(deps.pickedVoice() === id);
        return true;
      } catch (error) {
        deps.onError(error);
        return false;
      } finally {
        deps.setLoading(false);
        pending = null;
      }
    });
    pending = run;
    return run;
  };

  return {
    ensure,
    ensureAfterPending() {
      const start = epoch;
      return (pending ?? Promise.resolve(true)).then(() =>
        start === epoch ? ensure() : false,
      );
    },
    unloadOwn,
    open() {
      closed = false;
    },
    close() {
      closed = true;
      unloadOwn();
    },
    get loadedId() {
      return loaded;
    },
    get pending() {
      return pending;
    },
  };
}
