// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ReactElement, useState } from "react";
import { AlertDialog } from "@/components/ui/alert-dialog";
import { useFullAccessAllowed } from "@/features/auth";
import { FullAccessConfirmContent, PERMISSION_MODE_OPTIONS } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useClawStore } from "../store";
import type { ClawPermission } from "./permission";

export function ClawPermissionList({
  value,
  onChange,
}: {
  value: ClawPermission;
  onChange: (value: ClawPermission) => void;
}): ReactElement {
  const t = useT();
  const allowed = useFullAccessAllowed();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [confirming, setConfirming] = useState(false);
  return (
    <>
      <div
        role="radiogroup"
        aria-label={t("settings.general.permissions.sectionTitle")}
        className="-mx-4 -my-1 flex flex-col p-1.5 @md:-mx-5 @xl:-mx-6"
        data-claw-choice="permission"
      >
        {PERMISSION_MODE_OPTIONS.map((option, index) => {
          const chosen = option.value === value;
          const line = index > 0 && !chosen && PERMISSION_MODE_OPTIONS[index - 1].value !== value;
          const full = option.value === "full";
          return (
            <button
              key={option.value}
              type="button"
              role="radio"
              aria-checked={chosen}
              disabled={full && !allowed}
              onClick={() => {
                if (chosen) return;
                if (full) setConfirming(true);
                else onChange(option.value);
              }}
              className={cn(
                "group/permission w-full cursor-pointer rounded-[calc(var(--radius-2xl)-0.375rem)] px-2.5 text-left transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring @md:px-3.5 @xl:px-4.5 disabled:cursor-default disabled:opacity-50 disabled:hover:bg-transparent",
                // The line below belongs to the next row.
                "[&:hover+button>span]:border-transparent",
                full && "text-orange-700 dark:text-orange-400",
                !chosen ? "hover:bg-muted/60" : full ? "bg-orange-500/10" : "bg-[color-mix(in_oklab,var(--claw-tint,var(--primary))_12%,transparent)]",
              )}
              data-claw-permission={option.value}
            >
              <span
                className={cn(
                  "flex items-center gap-3 border-t py-3 transition-colors group-hover/permission:border-transparent",
                  line ? "border-border/60" : "border-transparent",
                )}
              >
                <option.icon
                  className={cn("size-4.5 shrink-0 transition-colors", chosen && !full && "text-primary")}
                  strokeWidth={1.75}
                />
                <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <span className="text-sm leading-snug font-medium">{t(option.labelKey)}</span>
                  <span className={cn("text-xs leading-snug", full ? "opacity-80" : "text-muted-foreground")}>
                    {full && !allowed
                      ? t("claw.settings.access.fullDisabled")
                      : // Unlike Chat's, a plain web search does not ask.
                        t(option.value === "ask" ? "claw.settings.approvals.modeAllHint" : option.descriptionKey)}
                  </span>
                </span>
                <span
                  aria-hidden={true}
                  className={cn(
                    "flex size-5 shrink-0 items-center justify-center rounded-full border-[1.5px] transition-colors",
                    !chosen
                      ? "border-muted-foreground/40 group-hover/permission:border-muted-foreground/70"
                      : full
                        ? "border-orange-500 bg-orange-500"
                        : "border-primary bg-primary",
                  )}
                >
                  <span
                    className={cn(
                      "size-2 rounded-full bg-white transition-transform duration-200 motion-reduce:transition-none",
                      !chosen && "scale-0",
                    )}
                  />
                </span>
              </span>
            </button>
          );
        })}
      </div>
      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <FullAccessConfirmContent
          description={t("claw.settings.access.confirmIntro", { name })}
          risks={t("claw.settings.access.confirmRisks")}
          onConfirm={() => {
            setConfirming(false);
            onChange("full");
          }}
          onClose={() => setConfirming(false)}
        />
      </AlertDialog>
    </>
  );
}
