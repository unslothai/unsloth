// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import { useSyncExternalStore } from "react";
import { listEngines, vllmHostSupported } from "../api/engines";

// One read shared by every hub row; "Checking..." (GPU probe, up to a minute) and failed reads are retried.
let available = false;
// The engine's GPU platform ("cuda" / "rocm"), read with `available`: ROCm vLLM refuses some formats.
let platform: string | null = null;
// vLLM or SGLang installed on a host that runs it: what loads FP8 / NVFP4 checkpoints.
let checkpointEngine = false;
let started = false;
let retries = 0;
let latest = 0;
const listeners = new Set<() => void>();

function publish(
  next: boolean,
  nextPlatform: string | null,
  nextCheckpointEngine: boolean,
) {
  if (
    next === available &&
    nextPlatform === platform &&
    nextCheckpointEngine === checkpointEngine
  ) {
    return;
  }
  available = next;
  platform = nextPlatform;
  checkpointEngine = nextCheckpointEngine;
  for (const listener of listeners) listener();
}

function retry() {
  if (retries >= 24) return;
  retries += 1;
  setTimeout(() => void refresh(), 5000);
}

async function refresh() {
  const request = ++latest;
  try {
    const engines = await listEngines();
    if (request !== latest) return;
    const vllm = engines.find((engine) => engine.engine === "vllm");
    publish(
      vllmHostSupported(engines),
      vllm?.platform ?? null,
      engines.some(
        (engine) =>
          (engine.engine === "vllm" || engine.engine === "sglang") &&
          engine.installed &&
          engine.unsupported_reason === null,
      ),
    );
    if (vllm?.unsupported_reason?.startsWith("Checking")) retry();
  } catch {
    if (request === latest) retry();
  }
}

function subscribe(listener: () => void) {
  const first = listeners.size === 0;
  listeners.add(listener);
  if (!started) {
    started = true;
    window.addEventListener("studio-engines-changed", () => {
      retries = 0;
      void refresh();
    });
  }
  // Re-read whenever the hub opens again.
  if (first) {
    retries = 0;
    void refresh();
  }
  return () => {
    listeners.delete(listener);
  };
}

export function useVllmAvailable(): boolean {
  return useSyncExternalStore(
    subscribe,
    () => available,
    () => false,
  );
}

/** The vLLM engine's GPU platform once the host can run it, else null. */
export function useVllmPlatform(): string | null {
  return useSyncExternalStore(
    subscribe,
    () => (available ? platform : null),
    () => null,
  );
}

const noSubscription = () => () => {};

/** vLLM or SGLang is installed and runnable here. Reads the engines only while `enabled`, so a picker
 *  that is closed costs nothing. */
export function useCheckpointEngineInstalled(enabled = true): boolean {
  return useSyncExternalStore(
    enabled ? subscribe : noSubscription,
    () => enabled && checkpointEngine,
    () => false,
  );
}
