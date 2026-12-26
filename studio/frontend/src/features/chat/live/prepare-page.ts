// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The page builder with the real libraries and compiler. Only ever loaded on demand: Vite provides
// both, and neither belongs in the chat's first download.

import { isWebKitGTK } from "@/components/ui/theme-view-transition";
import { compileReactPreview } from "../artifacts/react-preview/compile-api";
import { prepareReactPreview } from "../artifacts/react-preview/react-preview";
import { runtimeLoader } from "../artifacts/react-preview/runtime-manifest";
import { type PageBlock, createPageBuilder } from "./build-page";
import { liveColors } from "./live-colors";

const builder = createPageBuilder({
  runtime: runtimeLoader,
  compile: compileReactPreview,
  compileReact: prepareReactPreview,
  addressScripts: isWebKitGTK(navigator.platform, navigator.userAgent),
});

export const { livePage } = builder;

/** The page on its own, for a file and for the panel beside the chat. Throws if it can't be made. */
export async function pageFile(block: PageBlock): Promise<string> {
  const page = await builder.standalonePage(block, { white: liveColors().white });
  if ("reason" in page) throw new Error(page.reason);
  return page.html;
}
