// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ChangeEvent, type ComponentProps, useState } from "react";

type InputProps = ComponentProps<"input">;

/** Shows the typed text until blur. A number input reads a half-typed "." or "1e" as empty, so writing
 * the stored number back on that key would change the digits typed after it. */
export function useNumberDraft(
  value: InputProps["value"],
  onChange: InputProps["onChange"],
) {
  const [draft, setDraft] = useState<string | null>(null);
  return {
    type: "number",
    value: draft ?? value,
    onChange: (event: ChangeEvent<HTMLInputElement>) => {
      setDraft(event.target.value);
      onChange?.(event);
    },
    onBlur: () => setDraft(null),
  } as const;
}
