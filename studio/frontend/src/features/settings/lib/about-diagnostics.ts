// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { hardwareGpuMemoryGb } from "../../../hooks/gpu-vram.ts";
import { UNSLOTH_LLAMA_CPP_NAME } from "../../../lib/llama-cpp-name.ts";
import { npuVersionTag } from "../../npu/runtime-versions.ts";
import {
  type DesktopAppVersion,
  formatDesktopAppVersion,
} from "../desktop-app-version.ts";

type TextValue = string | null | undefined;

export type AboutDiagnosticsGpu = {
  name?: TextValue;
  vramTotalGb?: number | null;
  sharedMemory?: boolean;
  unifiedMemory?: boolean;
  sharedMemoryHostBackedGb?: number | null;
};

export type AboutDiagnosticsInput = {
  studioVersion?: TextValue;
  packageVersion?: TextValue;
  desktopAppVersion?: DesktopAppVersion;
  hardware?: {
    gpus?: readonly AboutDiagnosticsGpu[];
    torch?: TextValue;
    transformers?: TextValue;
    cuda?: TextValue;
    rocm?: TextValue;
    xpu?: TextValue;
    mlx?: TextValue;
    llamaCpp?: TextValue;
    audioCpp?: TextValue;
  } | null;
  llamaStatus?: {
    llama?: { installed_tag?: TextValue } | null;
    whisper?: { installed_tag?: TextValue } | null;
    audio?: { installed_tag?: TextValue } | null;
  } | null;
  npuStatus?: {
    hardware?: { present?: boolean } | null;
    versions?: {
      fastflowlm?: TextValue;
      lemonade?: TextValue;
    } | null;
  } | null;
  system?: {
    status?: TextValue;
    platform?: TextValue;
    device_backend?: TextValue;
    python_version?: TextValue;
    ml_packages?: {
      torch?: string;
      transformers?: string;
    };
  } | null;
};

function text(value: TextValue): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function addLine(lines: string[], label: string, value: TextValue): void {
  const content = text(value);
  if (content) lines.push(`${label}: ${content}`);
}

function gpuMemoryText(gpu: AboutDiagnosticsGpu): string | null {
  const memory = hardwareGpuMemoryGb({
    vramTotalGb: gpu.vramTotalGb ?? null,
    sharedMemory: gpu.sharedMemory,
    unifiedMemory: gpu.unifiedMemory,
    sharedMemoryHostBackedGb: gpu.sharedMemoryHostBackedGb,
  });
  if (!memory) return null;
  const gb = memory.gb < 1 ? memory.gb.toFixed(1) : Math.round(memory.gb);
  return `${gb} GiB${memory.integrated ? ", integrated" : ""}`;
}

export function formatAboutDiagnostics(input: AboutDiagnosticsInput): string {
  const lines: string[] = [];
  const hardware = input.hardware;
  const llamaStatus = input.llamaStatus;
  const npuStatus = input.npuStatus;
  // A pending or failed read carries placeholders ("Unknown", backend "cpu"), not this host.
  const system = input.system?.status === "ready" ? input.system : null;

  const desktop = input.desktopAppVersion;
  const version = desktop
    ? formatDesktopAppVersion(desktop, {
        loading: "Loading",
        unavailable: "Unavailable",
      })
    : input.studioVersion;
  addLine(lines, "Unsloth", version);
  addLine(lines, "Package", input.packageVersion);
  if (desktop) addLine(lines, "Backend Version", input.studioVersion);
  addLine(
    lines,
    UNSLOTH_LLAMA_CPP_NAME,
    hardware?.llamaCpp ?? llamaStatus?.llama?.installed_tag,
  );
  addLine(lines, "whisper.cpp", llamaStatus?.whisper?.installed_tag);
  addLine(
    lines,
    "audio.cpp",
    hardware?.audioCpp ?? llamaStatus?.audio?.installed_tag,
  );
  addLine(lines, "MLX", hardware?.mlx);
  if (npuStatus?.hardware?.present) {
    const fastflowlm = npuVersionTag(text(npuStatus.versions?.fastflowlm));
    if (fastflowlm) {
      addLine(lines, "FastFlowLM", fastflowlm);
      addLine(lines, "Lemonade", npuVersionTag(text(npuStatus.versions?.lemonade)));
    }
  }

  addLine(lines, "OS", system?.platform);
  addLine(lines, "Backend", system?.device_backend?.toUpperCase());

  const gpus = hardware?.gpus ?? [];
  gpus.forEach((gpu) => {
    const name = text(gpu.name);
    if (!name) return;
    const memory = gpuMemoryText(gpu);
    lines.push(`GPU: ${name}${memory ? ` (${memory})` : ""}`);
  });

  addLine(lines, "CUDA", hardware?.cuda);
  addLine(lines, "ROCm", hardware?.rocm);
  addLine(lines, "XPU", hardware?.xpu);
  addLine(lines, "Python", system?.python_version);
  addLine(lines, "Torch", hardware?.torch ?? system?.ml_packages?.torch);
  addLine(
    lines,
    "Transformers",
    hardware?.transformers ?? system?.ml_packages?.transformers,
  );

  return lines.join("\n").trim();
}
