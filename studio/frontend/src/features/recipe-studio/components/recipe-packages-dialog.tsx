// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Progress } from "@/components/ui/progress";
import { useT } from "@/i18n";
import type { ReactElement } from "react";
import { packagesGate, usePackagesStatus } from "../api/packages";
import { type PackagesStatus, packagesPercent } from "../utils/packages-gate";

const PHASE_KEYS = {
  preparing: "recipePackages.preparing",
  waiting: "recipePackages.waiting",
  downloading: "recipePackages.downloading",
  installing: "recipePackages.installing",
} as const;
const REASON_KEYS = {
  offline: "recipePackages.offline",
  // biome-ignore lint/style/useNamingConvention: api schema
  disk_full: "recipePackages.diskFull",
  failed: "recipePackages.failed",
} as const;

function PackagesDialogBody({
  status,
}: { status: PackagesStatus }): ReactElement {
  const t = useT();
  const failed = status.state === "failed";
  return (
    <DialogContent
      showCloseButton={false}
      onInteractOutside={(event) => event.preventDefault()}
    >
      <DialogHeader>
        <DialogTitle>
          {t(failed ? "recipePackages.failedTitle" : "recipePackages.title")}
        </DialogTitle>
        <DialogDescription>
          {t(
            failed
              ? REASON_KEYS[status.reason ?? "failed"]
              : "recipePackages.body",
          )}
        </DialogDescription>
      </DialogHeader>
      {!failed && (
        <div className="space-y-2" aria-live="polite">
          <Progress value={packagesPercent(status)} className="h-1.5" />
          <p className="text-xs text-muted-foreground">
            {t(PHASE_KEYS[status.phase ?? "preparing"], {
              packages: (status.packages ?? []).join(", "),
            })}
          </p>
        </div>
      )}
      <DialogFooter>
        <Button type="button" variant="outline" onClick={packagesGate.cancel}>
          {t("common.cancel")}
        </Button>
        {failed && (
          <Button type="button" variant="dark" onClick={packagesGate.retry}>
            {t("recipePackages.retry")}
          </Button>
        )}
      </DialogFooter>
    </DialogContent>
  );
}

/** Its own dialog, over the run, source and tool dialogs that can start the install. */
export function RecipePackagesDialog(): ReactElement {
  const status = usePackagesStatus();
  return (
    <Dialog open={status !== null}>
      {status && <PackagesDialogBody status={status} />}
    </Dialog>
  );
}
