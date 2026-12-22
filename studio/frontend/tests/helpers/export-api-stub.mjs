// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Stub for export-api.ts, whose import chain reaches JSX node cannot parse.

export const calls = [];
export const responses = new Map();

function record(name) {
  return async (...args) => {
    calls.push({ name, args });
    const answer = responses.get(name);
    if (typeof answer === "function") return answer(...args);
    if (answer instanceof Error) throw answer;
    return answer ?? { success: true, message: "ok", details: null };
  };
}

export function resetStub() {
  calls.length = 0;
  responses.clear();
}

export function finishedRun(request, outputs) {
  const steps =
    (request.merged?.length ?? 0) + (request.gguf ? 1 : 0) + (request.lora ? 1 : 0);
  return {
    id: request.op_id,
    phase: "success",
    steps_done: steps,
    steps_total: steps,
    outputs: outputs ?? Array(steps).fill(null),
    error: null,
    summary: request.summary ?? null,
  };
}

export async function startExportRun(request) {
  calls.push({ name: "startExportRun", args: [request] });
  const answer = responses.get("startExportRun");
  if (typeof answer === "function") return answer(request);
  if (answer instanceof Error) throw answer;
  return finishedRun(request, answer);
}

export const cancelExport = record("cancelExport");
export const getExportStatus = record("getExportStatus");

export function isRecoverableTransportError(error) {
  return error?.message === "Cloudflare 524";
}
