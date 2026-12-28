import { create } from "zustand";
import {
  type PendingNativeAttachments,
  dequeueNativeAttachments,
  enqueueNativeAttachments,
} from "./attachment-queue";
import type { NativeIntent } from "./types";

function moveQueuedAttachments(
  queues: PendingNativeAttachments,
  staleKeys: string[],
  targetKey: string,
): PendingNativeAttachments {
  let pending = queues;
  for (const key of staleKeys) {
    const queued = queues[key] ?? [];
    if (queued.length > 0) {
      pending = enqueueNativeAttachments(pending, targetKey, queued);
    }
    if (key in pending) {
      pending = { ...pending };
      delete pending[key];
    }
  }
  return pending;
}

interface NativeIntentState {
  pendingModelIntent: NativeIntent | null;
  // Keyed by chat: registration is async, so the active chat may change before these arrive.
  pendingAttachments: PendingNativeAttachments;
  pendingImageAttachments: PendingNativeAttachments;
  pendingOpenDocumentAttachments: PendingNativeAttachments;
  pendingAudioAttachments: PendingNativeAttachments;
  pendingVideoAttachments: PendingNativeAttachments;
  // Covers the registration window so a fast submit waits for the attachment.
  registeringImageDrops: number;
  registeringAudioDrops: number;
  registeringVideoDrops: number;
  // Per chat, so a failure elsewhere cannot cancel this composer's parked send.
  imageDropFailures: Record<string, number>;
  audioDropFailures: Record<string, number>;
  videoDropFailures: Record<string, number>;
  // A remounted composer cannot hand its batches over itself, so it leaves a note.
  imageDropOwners: Record<string, string>;
  audioDropOwners: Record<string, string>;
  videoDropOwners: Record<string, string>;
  // By owner: the message box can be replaced while its file is still read.
  readingDrops: Record<string, number>;
  addIntent: (intent: NativeIntent) => void;
  addAttachments: (targetKey: string, intents: NativeIntent[]) => void;
  addImageAttachments: (targetKey: string, intents: NativeIntent[]) => void;
  addOpenDocumentAttachments: (targetKey: string, intents: NativeIntent[]) => void;
  addAudioAttachments: (targetKey: string, intents: NativeIntent[]) => void;
  addVideoAttachments: (targetKey: string, intents: NativeIntent[]) => void;
  takeAttachments: (targetKey: string) => NativeIntent[];
  takeImageAttachments: (targetKey: string) => NativeIntent[];
  takeOpenDocumentAttachments: (targetKey: string) => NativeIntent[];
  takeAudioAttachments: (targetKey: string) => NativeIntent[];
  takeVideoAttachments: (targetKey: string) => NativeIntent[];
  beginImageDropRegistration: () => void;
  endImageDropRegistration: () => void;
  beginAudioDropRegistration: () => void;
  endAudioDropRegistration: () => void;
  beginVideoDropRegistration: () => void;
  endVideoDropRegistration: () => void;
  failImageDropRegistration: (targetKey: string) => void;
  failAudioDropRegistration: (targetKey: string) => void;
  failVideoDropRegistration: (targetKey: string) => void;
  noteImageDropOwner: (targetKey: string, identity: string) => void;
  claimImageAttachments: (identity: string, targetKey: string) => void;
  noteAudioDropOwner: (targetKey: string, identity: string) => void;
  claimAudioAttachments: (identity: string, targetKey: string) => void;
  noteVideoDropOwner: (targetKey: string, identity: string) => void;
  claimVideoAttachments: (identity: string, targetKey: string) => void;
  countReading: (owner: string, change: 1 | -1) => void;
  clearModelIntent: (intentId?: string) => void;
}

type KeysOf<T> = {
  [K in keyof NativeIntentState]: NativeIntentState[K] extends T ? K : never;
}[keyof NativeIntentState];
type QueueKey = KeysOf<PendingNativeAttachments>;
type OwnersKey = KeysOf<Record<string, string>>;

export const useNativeIntentStore = create<NativeIntentState>((set, get) => {
  const add = (key: QueueKey) => (targetKey: string, intents: NativeIntent[]) => {
    const current = get()[key];
    const pending = enqueueNativeAttachments(current, targetKey, intents);
    if (pending !== current) set({ [key]: pending });
  };
  const take = (key: QueueKey) => (targetKey: string) => {
    const current = get()[key];
    const [queued, pending] = dequeueNativeAttachments(current, targetKey);
    if (pending !== current) set({ [key]: pending });
    return queued;
  };
  const countRegistration = (key: KeysOf<number>, change: 1 | -1) => () =>
    set({ [key]: Math.max(0, get()[key] + change) });
  const failRegistration =
    (key: KeysOf<Record<string, number>>) => (targetKey: string) => {
      const current = get()[key];
      set({ [key]: { ...current, [targetKey]: (current[targetKey] ?? 0) + 1 } });
    };
  const noteOwner = (key: OwnersKey) => (targetKey: string, identity: string) => {
    if (identity) set({ [key]: { ...get()[key], [targetKey]: identity } });
  };
  const claim =
    (ownersKey: OwnersKey, ...queueKeys: QueueKey[]) =>
    (identity: string, targetKey: string) => {
      if (!identity) return;
      const state = get();
      const owners = { ...state[ownersKey] };
      const stale = Object.keys(owners).filter(
        (key) => owners[key] === identity && key !== targetKey,
      );
      if (stale.length === 0) return;
      for (const key of stale) delete owners[key];
      const next: Partial<NativeIntentState> = { [ownersKey]: owners };
      for (const key of queueKeys) {
        next[key] = moveQueuedAttachments(state[key], stale, targetKey);
      }
      set(next);
    };
  return {
    pendingModelIntent: null,
    pendingAttachments: {},
    pendingImageAttachments: {},
    pendingOpenDocumentAttachments: {},
    pendingAudioAttachments: {},
    pendingVideoAttachments: {},
    registeringImageDrops: 0,
    registeringAudioDrops: 0,
    registeringVideoDrops: 0,
    imageDropFailures: {},
    audioDropFailures: {},
    videoDropFailures: {},
    imageDropOwners: {},
    audioDropOwners: {},
    videoDropOwners: {},
    readingDrops: {},
    addAttachments: add("pendingAttachments"),
    addImageAttachments: add("pendingImageAttachments"),
    addOpenDocumentAttachments: add("pendingOpenDocumentAttachments"),
    addAudioAttachments: add("pendingAudioAttachments"),
    addVideoAttachments: add("pendingVideoAttachments"),
    takeAttachments: take("pendingAttachments"),
    takeImageAttachments: take("pendingImageAttachments"),
    takeOpenDocumentAttachments: take("pendingOpenDocumentAttachments"),
    takeAudioAttachments: take("pendingAudioAttachments"),
    takeVideoAttachments: take("pendingVideoAttachments"),
    beginImageDropRegistration: countRegistration("registeringImageDrops", 1),
    endImageDropRegistration: countRegistration("registeringImageDrops", -1),
    beginAudioDropRegistration: countRegistration("registeringAudioDrops", 1),
    endAudioDropRegistration: countRegistration("registeringAudioDrops", -1),
    beginVideoDropRegistration: countRegistration("registeringVideoDrops", 1),
    endVideoDropRegistration: countRegistration("registeringVideoDrops", -1),
    failImageDropRegistration: failRegistration("imageDropFailures"),
    failAudioDropRegistration: failRegistration("audioDropFailures"),
    failVideoDropRegistration: failRegistration("videoDropFailures"),
    noteImageDropOwner: noteOwner("imageDropOwners"),
    noteAudioDropOwner: noteOwner("audioDropOwners"),
    noteVideoDropOwner: noteOwner("videoDropOwners"),
    claimImageAttachments: claim(
      "imageDropOwners",
      "pendingImageAttachments",
      "pendingOpenDocumentAttachments",
    ),
    claimAudioAttachments: claim("audioDropOwners", "pendingAudioAttachments"),
    claimVideoAttachments: claim("videoDropOwners", "pendingVideoAttachments"),
    countReading: (owner, change) => {
      const readingDrops = { ...get().readingDrops };
      const count = (readingDrops[owner] ?? 0) + change;
      if (count > 0) readingDrops[owner] = count;
      else delete readingDrops[owner];
      set({ readingDrops });
    },
    addIntent: (intent) => {
      if (intent.kind !== "model") {
        return;
      }
      const current = get().pendingModelIntent;
      if (current?.path.token === intent.path.token) {
        return;
      }
      set({ pendingModelIntent: intent });
    },
    clearModelIntent: (intentId) => {
      const current = get().pendingModelIntent;
      if (intentId && current?.id !== intentId) {
        return;
      }
      set({ pendingModelIntent: null });
    },
  };
});
