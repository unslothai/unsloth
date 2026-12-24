// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fetchDeviceType, usePlatformStore } from "@/config/env";
import { isExternalModelId } from "./external-providers";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";

const COMPOSER = ".aui-composer-input";

/**
 * The backend's hardware check imports PyTorch: seconds, and hundreds of MB it keeps. An open page never asks for it,
 * but the first local model load needs it, so it starts with a click into the message box or the first typed
 * character, and Send finds it done.
 */
export function checkHardwareOnTyping(): () => void {
  let asked = false;
  // A settled check or a replaced backend clears this, so the next deferral is asked about again.
  const unsubscribe = usePlatformStore.subscribe((state) => {
    if (!state.detectionDeferred) asked = false;
  });
  const onIntent = (event: Event) => {
    if (asked || !usePlatformStore.getState().detectionDeferred) return;
    if (!(event.target instanceof Element) || !event.target.closest(COMPOSER)) return;
    if (isExternalModelId(useChatRuntimeStore.getState().params.checkpoint)) return;
    asked = true;
    void fetchDeviceType({ detectHardware: true }).catch(() => undefined);
  };
  const opts = { capture: true, passive: true } as const;
  document.addEventListener("input", onIntent, opts);
  document.addEventListener("pointerdown", onIntent, opts);
  return () => {
    unsubscribe();
    document.removeEventListener("input", onIntent, opts);
    document.removeEventListener("pointerdown", onIntent, opts);
  };
}
