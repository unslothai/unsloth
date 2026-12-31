// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const DOWNLOAD_DIR_STORAGE_KEY = "unsloth.studio.downloadDir";

/** The Model hub's "Download to" folder; null is the Models folder. */
export function getDownloadDir(): string | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const raw = window.localStorage.getItem(DOWNLOAD_DIR_STORAGE_KEY);
    return raw?.trim() ? raw : null;
  } catch {
    return null;
  }
}

type Send = (url: string, init: RequestInit) => Promise<Response>;

/** Asks for a plan that also looks into the folder downloads go to; the answer names the folder to use. */
export async function requestPlan(send: Send, url: string, body: object): Promise<Response> {
  const chosen = getDownloadDir() ?? "";
  const post = (to: string, payload: object) =>
    send(to, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  const plan = (download_dir: string) => post(url, { ...body, download_dir });
  const answer = await plan(chosen);
  if (answer.headers?.get("X-Unsloth-Refusal") !== "unknown-download-folder") return answer;
  // Chosen, but nothing went there yet.
  const added = await post("/api/hub/download-folder", { download_dir: chosen });
  if (added.ok) return plan(chosen);
  const here = await plan("");
  const files = here.ok ? ((await here.clone().json()) as { entries?: unknown[] }).entries : undefined;
  return files?.length ? added : here;
}
