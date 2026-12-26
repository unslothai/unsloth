// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Which browser engine shows this window, and whether pages may run inside its replies. A page that
// loops forever must not lock the reader out of Studio.

import { isWebKitGTK } from "../../../components/ui/theme-view-transition.ts";

export type PageEngine = "chromium" | "webkitgtk" | "firefox" | "webkit" | "unknown";

export function pageEngine(
  platform: string,
  userAgent: string,
  desktopApp: boolean,
): { engine: PageEngine; pages: boolean } {
  if (/Chrom(e|ium)\//.test(userAgent)) return { engine: "chromium", pages: true };
  if (isWebKitGTK(platform, userAgent)) return { engine: "webkitgtk", pages: desktopApp };
  if (/Firefox\//.test(userAgent)) return { engine: "firefox", pages: false };
  if (/AppleWebKit\//.test(userAgent)) return { engine: "webkit", pages: false };
  return { engine: "unknown", pages: false };
}
