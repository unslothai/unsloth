// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isTauri } from "@/lib/api-base";
import { Channel, invoke } from "@tauri-apps/api/core";

export function canProbeLinuxVoice(): boolean {
  return isTauri && /linux/i.test(navigator.userAgent);
}

// Shared only in flight, to find a later-installed dispatcher.
let checking: Promise<boolean> | undefined;
export function linuxVoiceAvailable(): Promise<boolean> {
  if (!canProbeLinuxVoice()) return Promise.resolve(false);
  return checking ??= invoke<boolean>("linux_system_voice_available")
    .catch(() => false)
    .finally(() => { checking = undefined; });
}

export function speakLinuxVoice(
  speech: { text: string; lang?: string; rate: number; pitch: number; volume: number },
  onEnd: (reason: "finished" | "cancelled" | "error", error?: Error) => void,
): () => void {
  const ended = new Channel<{ Ok: boolean } | { Err: string }>();
  ended.onmessage = (result) => {
    if ("Err" in result) onEnd("error", new Error(result.Err));
    else onEnd(result.Ok ? "finished" : "cancelled");
  };
  const started = invoke<number>("start_linux_system_voice", { speech, ended });
  void started.catch((error) => onEnd("error", new Error(String(error))));
  return () => {
    void started.then((id) => invoke("stop_linux_system_voice", { id })).catch(() => {});
    onEnd("cancelled");
  };
}
