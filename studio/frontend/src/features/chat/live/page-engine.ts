// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Which browser engine shows this window, and whether pages may run inside its replies. A page that
// loops forever must not lock the reader out of Studio.

import { isWebKitGTK } from "../../../components/ui/theme-view-transition.ts";

export type PageEngine = "chromium" | "webkitgtk" | "firefox" | "webkit" | "unknown";

/** Reads the user agent, because `navigator.userAgentData` is missing over plain http. */
export function pageEngine(
  platform: string,
  userAgent: string,
  desktopApp: boolean,
): { engine: PageEngine; pages: boolean } {
  // Edge and the Windows app as well. Only the page itself hangs.
  if (/Chrom(e|ium)\//.test(userAgent)) return { engine: "chromium", pages: true };
  // The whole window hangs. The app offers to reload then, other browsers don't.
  if (isWebKitGTK(platform, userAgent)) return { engine: "webkitgtk", pages: desktopApp };
  // The whole window hangs (Firefox 162).
  if (/Firefox\//.test(userAgent)) return { engine: "firefox", pages: false };
  // The macOS app, Safari and every browser on an iPhone. Not tested yet.
  if (/AppleWebKit\//.test(userAgent)) return { engine: "webkit", pages: false };
  return { engine: "unknown", pages: false };
}
