// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { isDeepStrictEqual } from "node:util";

export const settingsHttp = {
  settings: {} as Record<string, unknown>,
  getResponses: [] as Array<
    Record<string, unknown> | Promise<Record<string, unknown>>
  >,
  gets: 0,
  beforeConditionalApply: null as (() => void) | null,
  conditionalStatus: 200,
  puts: [] as Record<string, unknown>[],
  putFailures: [] as Array<{ status: number; detail?: unknown }>,
  release: null as (() => void) | null,
  putGate: null as Promise<void> | null,
  hold(): void {
    settingsHttp.gate = new Promise<void>((resolve) => {
      settingsHttp.release = resolve;
    });
  },
  gate: null as Promise<void> | null,
};

function matchesExpected(current: unknown, expected: unknown): boolean {
  if (expected && typeof expected === "object" && !Array.isArray(expected)) {
    if (!current || typeof current !== "object" || Array.isArray(current)) {
      return false;
    }
    return Object.entries(expected).every(
      ([key, value]) =>
        key in current &&
        matchesExpected((current as Record<string, unknown>)[key], value),
    );
  }
  // SQLite compares a JSON array by value, including order.
  return isDeepStrictEqual(current, expected);
}

function pathExists(current: unknown, path: string[]): boolean {
  let node = current;
  for (const segment of path) {
    if (
      node == null ||
      typeof node !== "object" ||
      Array.isArray(node) ||
      !(segment in node)
    ) {
      return false;
    }
    node = (node as Record<string, unknown>)[segment];
  }
  return true;
}

export function deepMerge(
  current: Record<string, unknown>,
  patch: Record<string, unknown>,
): Record<string, unknown> {
  // The backend's forget command: drop those keys first, never store the command.
  const { forgetInferenceParamsByModel: forget, ...rest } = patch;
  if (forget && typeof forget === "object") {
    const byModel = { ...(current.inferenceParamsByModel as Record<string, Record<string, unknown>>) };
    for (const [id, keys] of Object.entries(forget as Record<string, string[]>)) {
      const entry = byModel[id];
      if (!entry) continue;
      const kept = Object.fromEntries(
        Object.entries(entry).filter(([key]) => !keys.includes(key)),
      );
      if (Object.keys(kept).length > 0) byModel[id] = kept;
      else delete byModel[id];
    }
    current = { ...current, inferenceParamsByModel: byModel };
    patch = rest;
  }
  if ("editCustomPresets" in patch) {
    const { editCustomPresets, ...settings } = patch;
    const edits = editCustomPresets as Record<string, { name: string } | null>;
    const presets = (current.customPresets ?? []) as Array<{ name: string }>;
    current = {
      ...current,
      customPresets: [
        ...presets.filter(({ name }) => !Object.hasOwn(edits, name)),
        ...Object.values(edits).filter((preset) => preset !== null),
      ],
    };
    patch = settings;
  }
  const merged = { ...current };
  for (const [key, value] of Object.entries(patch)) {
    const existing = merged[key];
    merged[key] =
      existing &&
      typeof existing === "object" &&
      !Array.isArray(existing) &&
      value &&
      typeof value === "object" &&
      !Array.isArray(value)
        ? deepMerge(
            existing as Record<string, unknown>,
            value as Record<string, unknown>,
          )
        : value;
  }
  return merged;
}

function nextPutFailureResponse(): Response | null {
  const failure = settingsHttp.putFailures.shift();
  if (!failure) return null;
  return {
    ok: false,
    status: failure.status,
    json: async () => ({ detail: failure.detail ?? "temporary failure" }),
  } as Response;
}

export async function authFetch(
  url: string,
  init?: { method?: string; body?: string },
): Promise<Response> {
  let responseSettings = settingsHttp.settings;
  let applied: boolean | undefined;
  if (url.endsWith("/compare-and-set") && init?.method === "POST") {
    if (settingsHttp.conditionalStatus !== 200) {
      return {
        ok: false,
        status: settingsHttp.conditionalStatus,
        json: async () => ({
          detail:
            settingsHttp.conditionalStatus === 405
              ? "Method Not Allowed"
              : "Not Found",
        }),
      } as Response;
    }
    const request = JSON.parse(init.body ?? "{}") as {
      expected: Record<string, unknown>;
      expectedAbsent?: string[];
      expectedAbsentPaths?: string[][];
      patch: Record<string, unknown>;
    };
    settingsHttp.beforeConditionalApply?.();
    settingsHttp.beforeConditionalApply = null;
    responseSettings = settingsHttp.settings;
    applied =
      (request.expectedAbsent ?? []).every(
        (key) => !(key in settingsHttp.settings),
      ) &&
      (request.expectedAbsentPaths ?? []).every(
        (path) => !pathExists(settingsHttp.settings, path),
      ) &&
      matchesExpected(settingsHttp.settings, request.expected);
    if (applied) {
      settingsHttp.puts.push(request.patch);
      settingsHttp.settings = deepMerge(settingsHttp.settings, request.patch);
      responseSettings = settingsHttp.settings;
    }
  } else if (init?.method === "PUT") {
    settingsHttp.puts.push(JSON.parse(init.body ?? "{}"));
    if (settingsHttp.putGate) await settingsHttp.putGate;
    const failureResponse = nextPutFailureResponse();
    if (failureResponse) return failureResponse;
  } else {
    if (settingsHttp.gate) {
      await settingsHttp.gate;
    }
    settingsHttp.gets += 1;
    if (settingsHttp.getResponses.length > 0) {
      responseSettings = await (settingsHttp.getResponses.shift() ??
        settingsHttp.settings);
    }
  }
  return {
    ok: true,
    status: 200,
    json: async () => ({
      settings: responseSettings,
      ...(applied !== undefined ? { applied } : {}),
    }),
  } as Response;
}

export function getAuthSessionEpoch(): number {
  return 0;
}
