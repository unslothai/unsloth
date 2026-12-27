// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Plugin } from "vite";

const NAMING = / {4}if \(typeof value\.type === 'string'\) \{\n(?:(?: {6}.*)?\n)+? {4}\}\n/;

// The Markdown libraries' tree walk names a function per visited node, for stack traces only: slower than the visit.
export function withoutNodeNames(code: string): string {
  return code.replace(NAMING, "");
}

export function plainTreeWalk(): Plugin {
  return {
    name: "plain-tree-walk",
    transform: {
      filter: { id: /unist-util-visit-parents[\\/]lib[\\/]index\.js/ },
      handler(code) {
        const next = withoutNodeNames(code);
        if (next !== code) return { code: next, map: null };
        // Not an error: an install without the lock file may get a newer version, which works as it is.
        this.warn("unist-util-visit-parents changed: check whether this step is still needed");
      },
    },
  };
}
