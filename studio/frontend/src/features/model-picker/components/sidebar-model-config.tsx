// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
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
  return (
    <div
      className={cn(
        "flex min-w-0 items-center gap-3",
        failed && "rounded-lg bg-amber-500/[0.08] px-3 py-2",
      )}
    >
      <div className="min-w-0 flex-1">
        <p
          className="truncate text-ui-13 font-medium text-foreground"
          title={displayName}
        >
          {displayName}
        </p>
        {failed && (
          <p className="mt-0.5 text-ui-11 text-muted-foreground">
            Last load failed. Adjust its settings and load again.
          </p>
        )}
      </div>
      <Button
        type="button"
        variant="outline"
        size="sm"
        className="shrink-0"
        data-test-id="sidebar-edit-run-settings"
        onClick={onEdit}
      >
        {failed ? "Edit and load" : "Edit run settings"}
      </Button>
    </div>
  );
});
