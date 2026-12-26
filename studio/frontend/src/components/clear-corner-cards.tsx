// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useRef } from "react";

import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { watchComposerClearance } from "@/lib/toast-offset";

/** Put inside a menu or bar near the corner: update cards move above the ancestor that matches `of`, or wait. */
export function ClearCornerCards({ of }: { of: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  const uiSpaceScale = useUiSpaceScale();
  useEffect(() => {
    const surface = ref.current?.closest<HTMLElement>(of);
    return surface
      ? watchComposerClearance(surface, uiSpaceScale, "or-hide")
      : undefined;
  }, [of, uiSpaceScale]);
  return <span ref={ref} hidden={true} />;
}
