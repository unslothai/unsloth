// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, createContext, useContext } from "react";
import { createPortal } from "react-dom";

/** Where the forms in the prompt bar put their advanced settings: the panel beside the wall. */
export const RailAdvancedSlot = createContext<HTMLElement | null>(null);

export function RailAdvanced({
  description,
  children,
}: {
  description?: ReactNode;
  children: ReactNode;
}) {
  const slot = useContext(RailAdvancedSlot);
  if (!slot) return null;
  return createPortal(
    <>
      {description && (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          {description}
        </p>
      )}
      {children}
    </>,
    slot,
  );
}
