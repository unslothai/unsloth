// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const RELOADED = "unsloth_reloaded_for_missing_files";
const START_MS = 30_000;

/** A network change (Wi-Fi, VPN) cancels the requests in flight: load the page once more, only while it starts. */
export function reloadOnceForMissingFiles(page: Window = window): void {
  let starting = true;
  let reloading = false;
  page.setTimeout(() => {
    starting = false;
    page.sessionStorage.removeItem(RELOADED);
  }, START_MS);
  page.addEventListener("vite:preloadError", (event) => {
    if (!reloading) {
      if (!starting || page.sessionStorage.getItem(RELOADED)) return;
      page.sessionStorage.setItem(RELOADED, "1");
      reloading = true;
      page.location.reload();
    }
    event.preventDefault();
  });
}
