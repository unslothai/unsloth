// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fetchDeviceType, usePlatformStore } from "@/config/env";
import { hardwarePageOpenedLately } from "@/config/hardware-verdict";
import { isExternalModelId } from "./external-providers";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";

const COMPOSER = ".aui-composer-input";

/** Backend PyTorch import is slow, so detection starts early. */
export function checkHardwareOnTyping(): () => void {
  let asked = false;
  const ask = () => {
    if (asked) return;
    asked = true;
    void fetchDeviceType({ detectHardware: true }).catch(() => undefined);
  };
  const onVerdict = ({ detectionDeferred }: { detectionDeferred: boolean }) => {
    if (!detectionDeferred) asked = false;
    else if (hardwarePageOpenedLately()) ask();
  };
  const unsubscribe = usePlatformStore.subscribe(onVerdict);
  onVerdict(usePlatformStore.getState());
  const onIntent = (event: Event) => {
    if (!usePlatformStore.getState().detectionDeferred) return;
    if (!(event.target instanceof Element) || !event.target.closest(COMPOSER)) return;
    if (isExternalModelId(useChatRuntimeStore.getState().params.checkpoint)) return;
    ask();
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
