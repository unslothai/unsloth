// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";

import { Button } from "@/components/ui/button";
import { useFullAccessAllowed } from "@/features/auth/account-session";
import { useSettingsDialogStore } from "@/features/settings/stores/settings-dialog-store";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import { cn } from "@/lib/utils";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";

export const FULL_ACCESS_BANNER_HIDDEN_KEY =
  "unsloth_full_access_banner_hidden";

// The close button hides it until the next launch; "Don't show again" for good.
let closedThisSession = false;

function hiddenForGood(): boolean {
  try {
    return localStorage.getItem(FULL_ACCESS_BANNER_HIDDEN_KEY) === "true";
  } catch {
    return false;
  }
}

/** New-chat reminder that a saved Full access is in force. */
export function FullAccessBanner({
  className,
}: { className?: string }): ReactElement | null {
  const full = useChatRuntimeStore((s) => s.permissionMode === "full");
  const allowed = useFullAccessAllowed();
  const openSettings = useSettingsDialogStore((s) => s.openDialog);
  const [hidden, setHidden] = useState(
    () => closedThisSession || hiddenForGood(),
  );

  if (!(full && allowed) || hidden) {
    return null;
  }

  return (
    <section
      aria-label="Full access is on"
      data-full-access-banner=""
      className={cn(
        "glass-float-surface flex w-full items-center gap-4 rounded-[calc(22px*var(--ui-space-scale,1))] bg-white py-4 pr-3 pl-5 shadow-[var(--composer-shadow)] fade-in animate-in duration-300 dark:bg-card",
        className,
      )}
    >
      <ShieldAlertGlyph
        className="size-5 shrink-0 text-muted-foreground"
        strokeWidth={2}
      />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <span className="font-medium text-foreground text-sm">
          Full access is on
        </span>
        <span className="text-pretty text-muted-foreground text-xs leading-relaxed">
          Tools can edit any file and run commands with internet access, outside
          the sandbox and without asking. This raises the risk of data loss,
          exposed secrets and prompt injection.{" "}
          <button
            type="button"
            className="cursor-pointer text-foreground underline underline-offset-2"
            onClick={() =>
              openSettings("sandbox", { scrollTarget: "sandbox-permissions" })
            }
          >
            Learn more
          </button>
        </span>
      </div>
      <Button
        type="button"
        variant="dark"
        size="sm"
        className="shrink-0"
        onClick={() => {
          try {
            localStorage.setItem(FULL_ACCESS_BANNER_HIDDEN_KEY, "true");
          } catch {
            // Storage unavailable: still hide it for this session.
          }
          closedThisSession = true;
          setHidden(true);
        }}
      >
        Don't show again
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        aria-label="Close"
        className="shrink-0 text-muted-foreground"
        onClick={() => {
          closedThisSession = true;
          setHidden(true);
        }}
      >
        <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-4" />
      </Button>
    </section>
  );
}
