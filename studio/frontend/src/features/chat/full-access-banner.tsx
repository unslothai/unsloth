// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useState } from "react";

import { Button } from "@/components/ui/button";
import { useFullAccessAllowed } from "@/features/auth/account-session";
import { useT } from "@/i18n";
import { openExternalLink } from "@/lib/open-link";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import { cn } from "@/lib/utils";
import { SANDBOX_DOCS_URL } from "./sandbox-level";
import {
  FULL_ACCESS_BANNER_HIDDEN_KEY,
  useChatRuntimeStore,
} from "./stores/chat-runtime-store";

let closedThisSession = false;

function hiddenForGood(): boolean {
  try {
    return localStorage.getItem(FULL_ACCESS_BANNER_HIDDEN_KEY) === "true";
  } catch {
    return false;
  }
}

export function FullAccessBanner({
  className,
}: { className?: string }): ReactElement | null {
  const t = useT();
  const full = useChatRuntimeStore((s) => s.permissionMode === "full");
  const allowed = useFullAccessAllowed();
  const [hidden, setHidden] = useState(
    () => closedThisSession || hiddenForGood(),
  );

  if (!(full && allowed) || hidden) {
    return null;
  }

  return (
    <section
      aria-label={t("permissionMenu.banner.title")}
      data-full-access-banner=""
      className={cn(
        "glass-float-surface flex w-full items-center gap-4 rounded-[calc(22px*var(--ui-space-scale,1))] bg-white py-3.5 pr-3 pl-4 shadow-[var(--composer-shadow)] fade-in animate-in duration-300 dark:bg-card",
        className,
      )}
    >
      <ShieldAlertGlyph
        className="mx-2.5 size-5 shrink-0 text-muted-foreground"
        strokeWidth={2}
      />
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <span className="font-medium text-foreground text-sm">
          {t("permissionMenu.banner.title")}
        </span>
        <span className="text-pretty text-muted-foreground text-xs leading-relaxed">
          {t("permissionMenu.banner.description")}{" "}
          <button
            type="button"
            className="cursor-pointer text-foreground underline underline-offset-2"
            onClick={() => openExternalLink(SANDBOX_DOCS_URL)}
          >
            {t("settings.sandbox.learnMore")}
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
            // Storage unavailable.
          }
          closedThisSession = true;
          setHidden(true);
        }}
      >
        {t("permissionMenu.banner.dontShowAgain")}
      </Button>
      <Button
        type="button"
        variant="ghost"
        size="icon-sm"
        aria-label={t("common.close")}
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
