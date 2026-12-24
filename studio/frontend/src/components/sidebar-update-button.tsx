// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/utils";
import { Download01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";

/** What is left of an update card once it is closed. */
export function SidebarUpdateButton({
  label,
  updating,
  onClick,
  className,
}: {
  label: string;
  updating: boolean;
  onClick: () => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={updating}
      onClick={onClick}
      data-testid="sidebar-update-button"
      className={cn(
        "flex size-[calc(28px*var(--ui-space-scale,1))] items-center justify-center rounded-full bg-primary text-primary-foreground transition-colors hover:bg-primary/80 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        className,
      )}
    >
      {updating ? (
        <Spinner
          label={label}
          className="size-[calc(15px*var(--ui-space-scale,1))]"
        />
      ) : (
        <HugeiconsIcon
          icon={Download01Icon}
          strokeWidth={2}
          aria-hidden="true"
          className="size-[calc(16px*var(--ui-space-scale,1))]"
        />
      )}
    </button>
  );
}
