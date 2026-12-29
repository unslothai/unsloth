// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { fetchDeviceType, usePlatformStore } from "@/config/env";
import { authFetch } from "@/features/auth";
import { useInferenceGpuInfo } from "@/hooks/use-gpu-info";
import {
  refreshHardwareInfo,
  useHardwareInfo,
} from "@/hooks/use-hardware-info";
import { systemUrl } from "@/hooks/use-system";
import { useEffect, useState } from "react";
import { onboardingAccelerator } from "./lib/accelerator";
import { videoAvailable } from "./lib/pages";

export type DeviceSummary =
  | { status: "checking" }
  | { status: "error" }
  | {
      status: "ready";
      gpuName: string | null;
      gpuCount: number;
      vramGb: number | null;
      unifiedMemory: boolean;
      appleSilicon: boolean;
      ramGb: number | null;
      train: boolean;
      /** The full install adds it. */
      trainLater: boolean;
      image: boolean;
      video: boolean;
    };

async function readRamGb(): Promise<number | null> {
  try {
    const res = await authFetch(systemUrl(false));
    if (!res.ok) return null;
    const data = (await res.json()) as { memory?: Record<string, unknown> };
    const total = data.memory?.total_gb;
    return typeof total === "number" ? total : null;
  } catch {
    return null;
  }
}

const DETECT_POLL_MS = 1500;
const DETECT_TIMEOUT_MS = 60_000;

// Reactive: on first run the verdict is still a guess at mount.
export function useDeviceSummary(): DeviceSummary {
  const hardware = useHardwareInfo();
  const inference = useInferenceGpuInfo();
  const unknown = usePlatformStore((s) => s.capabilitiesUnknown());
  const appleSilicon = usePlatformStore((s) => s.appleSilicon);
  const chatOnly = usePlatformStore((s) => s.isChatOnly());
  const trainUnavailable = usePlatformStore((s) => s.isTrainUnavailable());
  const trainLater = usePlatformStore(
    (s) => s.chatOnlyReason === "no_torch" && s.chatOnlyHint === null,
  );
  const [ramGb, setRamGb] = useState<number | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;
    const deadline = Date.now() + DETECT_TIMEOUT_MS;
    const probe = async () => {
      await fetchDeviceType({ detectHardware: true }).catch(() => undefined);
      if (cancelled) return;
      if (!usePlatformStore.getState().capabilitiesUnknown()) {
        // GPU fields cached before detection settled would be stale.
        void refreshHardwareInfo();
        return;
      }
      if (Date.now() > deadline) {
        setFailed(true);
        return;
      }
      timer = window.setTimeout(probe, DETECT_POLL_MS);
    };
    void probe();
    void readRamGb().then((gb) => {
      if (!cancelled) setRamGb(gb);
    });
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  if (failed) return { status: "error" };
  if (unknown || !hardware.loaded) return { status: "checking" };
  return {
    status: "ready",
    ...onboardingAccelerator(hardware, inference, appleSilicon),
    appleSilicon,
    ramGb,
    train: !trainUnavailable,
    trainLater: trainUnavailable && trainLater,
    // Without PyTorch the native engine makes the pictures.
    image: !chatOnly || trainLater,
    video: videoAvailable(chatOnly, hardware.videoSupported),
  };
}
