// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch, hasAuthToken } from "@/features/auth";
import { isTauri } from "@/lib/api-base";
import { useEffect } from "react";
import { watchDiffusionTraining } from "../lib/diffusion-training-activity";
import { subscribeToTrainingActivity } from "../lib/training-activity";
import {
  isTrainingStartPending,
  useTrainingRuntimeStore,
} from "../stores/training-runtime-store";

let currentHandler: ((e: BeforeUnloadEvent) => void) | null = null;

// Desktop quit never fires beforeunload, so Rust needs this flag.
function publishTrainingActive(active: boolean): void {
  if (!isTauri) return;
  void import("@tauri-apps/api/core")
    .then(({ invoke }) => invoke("set_training_active", { active }))
    .catch(() => {});
}

async function readDiffusionTraining(): Promise<boolean> {
  if (!hasAuthToken()) throw new Error("Not signed in yet");
  const response = await authFetch("/api/train/diffusion/status");
  if (response.status === 401 || response.status === 403 || response.status === 404) return false;
  if (!response.ok) throw new Error(response.statusText);
  return Boolean(((await response.json()) as { active?: boolean }).active);
}

export function useTrainingUnloadGuard() {
  useEffect(() => {
    const handler = (e: BeforeUnloadEvent) => {
      if (!isTrainingStartPending(useTrainingRuntimeStore.getState())) {
        return;
      }
      e.preventDefault();
      e.returnValue = "";
    };
    currentHandler = handler;
    window.addEventListener("beforeunload", handler);
    return () => {
      if (currentHandler === handler) {
        currentHandler = null;
      }
      window.removeEventListener("beforeunload", handler);
    };
  }, []);

  useEffect(() => {
    if (!isTauri) return;
    const active = { text: false, media: false };
    const publish = (kind: keyof typeof active) => (now: boolean) => {
      active[kind] = now;
      publishTrainingActive(active.text || active.media);
    };
    const stopText = subscribeToTrainingActivity(publish("text"));
    const stopMedia = watchDiffusionTraining(publish("media"), readDiffusionTraining);
    return () => {
      stopText();
      stopMedia();
    };
  }, []);
}

export function removeTrainingUnloadGuard() {
  if (currentHandler) {
    window.removeEventListener("beforeunload", currentHandler);
    currentHandler = null;
  }
  publishTrainingActive(false);
}
