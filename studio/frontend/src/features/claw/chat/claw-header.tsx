// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactElement, ReactNode } from "react";
import { useClawStore } from "../store";

/** The Claw window's header, in the chat header's slot. */
export function ClawHeader({
  meterHost,
  browserToggle,
}: {
  meterHost: ReactNode;
  browserToggle: ReactNode;
}): ReactElement {
  const status = useClawStore((state) => state.status);
  return (
    <>
      <div className="pointer-events-auto flex min-w-0 items-center gap-2" data-claw-header="">
        <span className="truncate font-heading text-ui-15 font-semibold">{status?.name ?? "Claw"}</span>
      </div>
      <div className="pointer-events-auto ml-auto flex items-center gap-1 *:shrink-0">
        {meterHost}
        {browserToggle}
      </div>
    </>
  );
}
