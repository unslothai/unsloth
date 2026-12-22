// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";
import {
  generatorRepo,
  useCreateImageConfirmStore,
  useCreateImagePickerStore,
  useCreateImageStore,
} from "@/features/chat";
import { patchClawSettings } from "../api";

type Waiting = { before: unknown; chatOn: boolean };
let waiting: Waiting | null = null;

/** Chat's own image picker, with the pick kept for the agent. */
export function openClawImagePicker(): void {
  waiting = {
    before: useCreateImageConfirmStore.getState().latest,
    chatOn: useCreateImageStore.getState().enabled,
  };
  useCreateImagePickerStore.getState().setOpen(true);
}

/** Saves the model once it is downloaded or loading, which can be long after the menu closed. */
export function useClawImagePick(onPicked: () => void): void {
  const picked = useRef(onPicked);
  picked.current = onPicked;
  useEffect(() => {
    const stop = useCreateImageStore.subscribe(({ generator }) => {
      const { latest } = useCreateImageConfirmStore.getState();
      if (!waiting || !latest || latest === waiting.before || !generator) return;
      if (generatorRepo(generator).toLowerCase() !== latest.repoId.toLowerCase()) return;
      const { chatOn } = waiting;
      waiting = null;
      void patchClawSettings({ images: { model: generator } }).then(
        () => picked.current(),
        () => undefined,
      );
      // The picker also turns on Create image in normal chats, which nobody asked for here.
      if (!chatOn) queueMicrotask(() => useCreateImageStore.getState().setEnabled(false));
    });
    return () => {
      waiting = null;
      stop();
    };
  }, []);
}
