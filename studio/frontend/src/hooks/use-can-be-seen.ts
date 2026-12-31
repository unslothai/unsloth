// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { watchCanBeSeen } from "@/lib/watch-can-be-seen";
import { type RefObject, useEffect, useState } from "react";
import { flushSync } from "react-dom";

export function useCanBeSeen(ref: RefObject<HTMLElement | null>): boolean {
  const [canBeSeen, setCanBeSeen] = useState(true);

  useEffect(() => {
    if (!ref.current) {
      return;
    }
    return watchCanBeSeen(ref.current, (next) => {
      // Show synchronously: a later frame would still have the old drawing.
      if (next) {
        flushSync(() => setCanBeSeen(true));
      } else {
        setCanBeSeen(false);
      }
    });
  }, [ref]);

  return canBeSeen;
}
