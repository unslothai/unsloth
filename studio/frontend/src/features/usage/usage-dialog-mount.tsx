// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactElement, Suspense, lazy, useEffect } from "react";
import { closeUsage, useUsageDialogStore } from "./usage-dialog-store";

const UsageDialog = lazy(() =>
  import("./usage-dialog").then((module) => ({ default: module.UsageDialog })),
);

function OpenUsageDialog(): ReactElement | null {
  const open = useUsageDialogStore((state) => state.open);
  // Signing out unmounts this; the next sign-in must not find it open.
  useEffect(() => closeUsage, []);
  return open ? (
    <Suspense fallback={null}>
      <UsageDialog />
    </Suspense>
  ) : null;
}

export function UsageDialogMount({
  active,
}: { active: boolean }): ReactElement | null {
  return active ? <OpenUsageDialog /> : null;
}
