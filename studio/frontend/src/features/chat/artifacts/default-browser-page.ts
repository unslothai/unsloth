// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { apiUrl, isTauri } from "@/lib/api-base";
import { openExternalLink } from "@/lib/open-link";
import { toast } from "@/lib/toast";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";

export class PageOpenError extends Error {}

/** The web tab opens before any await so the popup blocker allows it. */
export async function openInDefaultBrowser(page: string | (() => Promise<string>)): Promise<void> {
  const tab = isTauri ? null : window.open("", "_blank");
  if (tab) tab.opener = null;
  try {
    const html = typeof page === "string" ? page : await page();
    const response = await authFetch(apiUrl("/api/inference/artifact-preview-page"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        html,
        allow_network: useChatRuntimeStore.getState().allowArtifactNetworkAccess,
      }),
    });
    if (response.status === 413) throw new PageOpenError("This page is too large to open in your browser.");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const { path } = (await response.json()) as { path: string };
    const url = new URL(apiUrl(path), window.location.href).href;
    if (tab) tab.location.href = url;
    else openExternalLink(url);
  } catch (error) {
    tab?.close();
    toast.error(error instanceof PageOpenError ? error.message : "Couldn't open the page in your browser.");
  }
}
