// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactNode } from "react";

/** A translated string whose <b>words</b> show in bold. */
export function bold(text: string): ReactNode {
  return text
    .split(/<\/?b>/)
    .map((part, index) =>
      index % 2 ? (
        <strong key={part} className="font-semibold text-foreground">
          {part}
        </strong>
      ) : (
        part
      ),
    );
}
