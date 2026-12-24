// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { memo } from "react";

interface SidebarRunSettingsRowProps {
  displayName: string;
  failed?: boolean;
  onEdit: () => void;
}

// Run settings live in the model picker; the sidebar only points there.
export const SidebarRunSettingsRow = memo(function SidebarRunSettingsRow({
  displayName,
  failed = false,
  onEdit,
}: SidebarRunSettingsRowProps) {
  const t = useT();
  return (
    <div
      className={cn(
        "flex min-w-0 flex-col items-start gap-2",
        failed && "rounded-lg bg-amber-500/[0.08] px-3 py-2",
      )}
    >
      <div className="w-full min-w-0">
        <p
          className="truncate text-ui-13 font-medium text-foreground"
          title={displayName}
        >
          {displayName}
        </p>
        {failed && (
          <p className="mt-0.5 text-ui-11 text-muted-foreground">
            {t("runSettings.modelRow.loadFailed")}
          </p>
        )}
      </div>
      <Button
        type="button"
        variant="outline"
        size="sm"
        data-test-id="sidebar-edit-run-settings"
        onClick={onEdit}
      >
        {t(failed ? "runSettings.modelRow.editAndLoad" : "runSettings.modelRow.edit")}
      </Button>
    </div>
  );
});
