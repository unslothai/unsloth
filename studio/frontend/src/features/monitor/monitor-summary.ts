// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { formatTemperature } from "../../components/monitor-details.ts";
import type { GpuDevice, SystemInfoResponse } from "../../hooks/use-system.ts";
import { UNSLOTH_LLAMA_CPP_NAME } from "../../lib/llama-cpp-name.ts";
import type { ApiMonitorResponse } from "../chat/types/api.ts";
import {
  type LiveCounters,
  formatTokens,
  lastReply,
  monitorModels,
  recentRequests,
  requestTotals,
} from "./live-history.ts";

function gib(value: number): string {
  return `${value.toFixed(1)} GiB`;
}

function gpuLine(device: GpuDevice): string {
  const parts = [
    device.gpu_utilization_pct != null
      ? `${Math.round(device.gpu_utilization_pct)}% load`
      : null,
    device.vram_used_gb != null && device.memory_total_gb
      ? `${gib(device.vram_used_gb)} / ${gib(device.memory_total_gb)}`
      : null,
    device.temperature_c != null
      ? formatTemperature(device.temperature_c)
      : null,
    device.power_draw_w != null ? `${Math.round(device.power_draw_w)} W` : null,
  ].filter(Boolean);
  return `- GPU: ${device.name ?? "unknown"}${parts.length > 0 ? `, ${parts.join(", ")}` : ""}`;
}

export function monitorSummary({
  api,
  system,
  counters,
  gpus,
  at,
  showModels = false,
}: {
  api: ApiMonitorResponse | null;
  system: SystemInfoResponse | null;
  counters: LiveCounters | null;
  gpus: readonly GpuDevice[];
  at: Date;
  showModels?: boolean;
}): string {
  const lines = [
    `Unsloth Monitor, ${at.toISOString().replace("T", " ").slice(0, 19)} UTC`,
  ];
  if (showModels) {
    lines.push("- All models");
  }
  for (const { model, context_length: context } of monitorModels(api)) {
    lines.push(
      `- Model: ${model}${context ? ` (${formatTokens(context)} context)` : ""}`,
    );
  }
  const entries = recentRequests(api, Number.POSITIVE_INFINITY);
  const totals = requestTotals(entries);
  const last = lastReply(entries, (entry) => entry.tok_per_sec != null);
  if (last) {
    const parts = [
      `${last.tok_per_sec?.toFixed(1)} tok/s generation`,
      last.prompt_tok_per_sec != null
        ? `${Math.round(last.prompt_tok_per_sec)} tok/s prompt reading`
        : null,
      last.ttft_ms != null
        ? `${Math.round(last.ttft_ms)} ms to first token`
        : null,
    ].filter(Boolean);
    const model = showModels && last.model ? ` (${last.model})` : "";
    lines.push(`- Last reply${model}: ${parts.join(", ")}`);
  }
  if (totals.finished > 1 && totals.outputRate != null) {
    lines.push(
      `- ${totals.finished} requests: ${totals.outputRate.toFixed(1)} tok/s average generation, ${formatTokens(totals.outputTokens)} tokens out`,
    );
  }
  if (system) {
    const cpu = [
      counters?.cpu.name ?? null,
      system.cpu?.logical_count ? `${system.cpu.logical_count} threads` : null,
      system.cpu?.usage_percent != null
        ? `${Math.round(system.cpu.usage_percent)}%`
        : null,
      counters?.cpu.temperature_c != null
        ? formatTemperature(counters.cpu.temperature_c)
        : null,
    ].filter(Boolean);
    lines.push(`- CPU: ${cpu.join(", ")}`);
    const memory = system.memory;
    if (memory?.total_gb) {
      lines.push(
        `- Memory: ${gib(memory.total_gb - memory.available_gb)} / ${gib(memory.total_gb)}`,
      );
    }
  }
  for (const device of gpus) {
    lines.push(gpuLine(device));
  }
  if (system?.platform && system.platform !== "Unknown") {
    lines.push(`- Platform: ${system.platform}, ${system.device_backend}`);
  }
  const software = counters?.software;
  const versions = [
    software?.studio ? `Studio ${software.studio}` : null,
    software?.llama_cpp
      ? `${UNSLOTH_LLAMA_CPP_NAME} ${software.llama_cpp}`
      : null,
    software?.nvidia_driver ? `NVIDIA driver ${software.nvidia_driver}` : null,
    software?.cuda ? `CUDA ${software.cuda}` : null,
    software?.rocm ? `ROCm ${software.rocm}` : null,
  ].filter(Boolean);
  if (versions.length > 0) {
    lines.push(`- Versions: ${versions.join(", ")}`);
  }
  return lines.join("\n");
}
