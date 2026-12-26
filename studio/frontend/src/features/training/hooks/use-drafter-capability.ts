// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { useHfTokenStore } from "@/features/hub";
import { getDrafterCapability } from "../api/train-api";
import { useTrainingConfigStore } from "../stores/training-config-store";

// Mount in both modes: start needs this to send `drafter`. Shared per (model, token); retries while active.
let lastProbe: { key: string; failed: boolean; done: boolean } | null = null;
const RETRY_MS = 15_000;

export function useDrafterCapability(active: boolean): void {
  const { selectedModel, capabilityFor, setDrafterCapability } =
    useTrainingConfigStore(
      useShallow((state) => ({
        selectedModel: state.selectedModel,
        capabilityFor: state.drafterCapability?.model_name ?? null,
        setDrafterCapability: state.setDrafterCapability,
      })),
    );
  const token = useHfTokenStore((state) => state.token);
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => {
      if (lastProbe?.failed) {
        lastProbe = null;
        setRetry((n) => n + 1);
      }
    }, RETRY_MS);
    return () => clearInterval(id);
  }, [active]);

  useEffect(() => {
    const key = `${selectedModel}\u0000${token}`;
    if (!active) {
      if (lastProbe?.failed) lastProbe = null;
      return;
    }
    if (
      !selectedModel ||
      (capabilityFor === selectedModel && lastProbe?.key === key)
    )
      return;
    lastProbe = { key, failed: false, done: false };
    const controller = new AbortController();
    getDrafterCapability(selectedModel, controller.signal, token)
      .then((capability) => {
        if (controller.signal.aborted) return;
        lastProbe = {
          key,
          failed: Boolean(capability.inconclusive),
          done: true,
        };
        // Key on the asked name; the backend may echo a resolved path.
        setDrafterCapability({ ...capability, model_name: selectedModel });
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        lastProbe = { key, failed: true, done: true };
        setDrafterCapability({
          model_name: selectedModel,
          has_native_mtp: false,
          strategy: null,
          supported: false,
          reason: error instanceof Error ? error.message : String(error),
          vllm: false,
          llama_cpp: false,
        });
      });
    return () => {
      controller.abort();
      if (lastProbe?.key === key && !lastProbe.done) lastProbe = null;
    };
  }, [
    active,
    selectedModel,
    capabilityFor,
    token,
    setDrafterCapability,
    retry,
  ]);
}
