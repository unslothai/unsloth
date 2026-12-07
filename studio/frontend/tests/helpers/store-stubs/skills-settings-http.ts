// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  authFetch as settingsAuthFetch,
  getAuthSessionEpoch,
  settingsHttp,
} from "./settings-http.ts";

export { getAuthSessionEpoch, settingsHttp };

export type MockSkillDiskEntry = {
  name: string;
  description: string;
  source: "agents" | "claude" | "bundled";
  valid: boolean;
  shadowed: boolean;
};

export const skillsServer = {
  catalog: [] as MockSkillDiskEntry[],
  overrides: new Map<string, boolean>(),
  globalReads: 0,
  globalWrites: 0,
  /** Set to hold the next bulk PUT until it resolves, so a chat can open mid-write. */
  holdBulkWrite: null as Promise<void> | null,
  reset(entries: MockSkillDiskEntry[] = []): void {
    skillsServer.holdBulkWrite = null;
    skillsServer.catalog = entries.map((e) => ({ ...e }));
    skillsServer.overrides.clear();
    skillsServer.globalReads = 0;
    skillsServer.globalWrites = 0;
  },
  effectiveCatalog() {
    return skillsServer.catalog.map((entry) => ({
      ...entry,
      enabled:
        skillsServer.overrides.get(entry.name) ?? entry.source !== "bundled",
    }));
  },
};

export async function authFetch(
  url: string,
  init?: { method?: string; body?: string },
): Promise<Response> {
  if (url === "/api/skills" && (!init?.method || init.method === "GET")) {
    skillsServer.globalReads += 1;
    return {
      ok: true,
      status: 200,
      json: async () => skillsServer.effectiveCatalog(),
    } as Response;
  }
  if (url === "/api/skills" && init?.method === "PUT") {
    if (skillsServer.holdBulkWrite) await skillsServer.holdBulkWrite;
    skillsServer.globalWrites += 1;
    const body = JSON.parse(init.body ?? "{}") as { enabled: boolean | null };
    if (body.enabled === null) {
      skillsServer.overrides.clear();
    } else {
      for (const entry of skillsServer.catalog) {
        if (!entry.valid || entry.shadowed) continue;
        const defaultOn = entry.source !== "bundled";
        if (body.enabled === defaultOn) skillsServer.overrides.delete(entry.name);
        else skillsServer.overrides.set(entry.name, body.enabled);
      }
    }
    return {
      ok: true,
      status: 200,
      json: async () => skillsServer.effectiveCatalog(),
    } as Response;
  }
  if (url.startsWith("/api/skills/") && url.endsWith("/enabled") && init?.method === "PUT") {
    skillsServer.globalWrites += 1;
    const name = decodeURIComponent(url.split("/")[3] ?? "");
    const body = JSON.parse(init.body ?? "{}") as { enabled: boolean };
    const found = skillsServer.catalog.find(
      (entry) => entry.valid && !entry.shadowed && entry.name === name,
    );
    if (!found) {
      return {
        ok: false,
        status: 404,
        json: async () => ({ detail: `Skill '${name}' was not found.` }),
      } as Response;
    }
    const defaultOn = found.source !== "bundled";
    if (body.enabled === defaultOn) skillsServer.overrides.delete(name);
    else skillsServer.overrides.set(name, body.enabled);
    return {
      ok: true,
      status: 200,
      json: async () => ({ ...found, enabled: body.enabled }),
    } as Response;
  }
  return settingsAuthFetch(url, init);
}
