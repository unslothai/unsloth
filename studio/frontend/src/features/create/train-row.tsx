// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { HugeiconsIcon } from "@hugeicons/react";

import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

/** Under the models to pick from: making one of your own. */
export function TrainRow({
  note,
  blocked,
  onOpen,
}: {
  note: string;
  /** Why it cannot run now; the row stays, greyed, and says so. */
  blocked?: string;
  onOpen: () => void;
}) {
  return (
    <div className="mr-2 border-t border-border/60 pt-2 pb-2.5">
      <button
        type="button"
        data-testid="picker-train"
        aria-disabled={blocked ? true : undefined}
        onClick={() =>
          blocked ? toast.info(blocked, { id: "create-train" }) : onOpen()
        }
        className={cn(
          "flex w-full items-center gap-2.5 rounded-full py-2 pr-3 pl-2.5 text-left text-ui-13 outline-none transition-colors hover:bg-sidebar-accent focus-visible:bg-sidebar-accent focus-visible:ring-1 focus-visible:ring-ring",
          blocked && "opacity-50",
        )}
      >
        <HugeiconsIcon
          icon={TestTubeOutlineIcon}
          strokeWidth={1.75}
          className="size-4 shrink-0"
        />
        <span className="shrink-0 font-medium">Train your own</span>
        <span className="min-w-0 truncate text-muted-foreground">{note}</span>
        <HugeiconsIcon
          icon={ChevronRightStandardIcon}
          className="ml-auto size-3.5 shrink-0 text-muted-foreground"
        />
      </button>
    </div>
  );
}
