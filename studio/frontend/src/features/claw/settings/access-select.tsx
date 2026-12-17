// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ReactElement, useState } from "react";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { useFullAccessAllowed } from "@/features/auth";
import { useT } from "@/i18n";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import { useClawStore } from "../store";
import { ChoiceRow } from "./settings-ui";

/** Where the claw's tools run; full access only after a confirmation that says what it reaches.
 * The claw's own words: its approvals still apply with full access, unlike Chat's Full access. */
export function ClawAccessChoice({
  value,
  onChange,
}: {
  value: "sandbox" | "full";
  onChange: (value: "sandbox" | "full") => void;
}): ReactElement {
  const t = useT();
  const allowed = useFullAccessAllowed();
  const name = useClawStore((state) => state.status?.name) || t("claw.defaultName");
  const [confirming, setConfirming] = useState(false);
  return (
    <>
      <ChoiceRow
        name="access"
        label={t("claw.settings.access.label")}
        value={value}
        recommendedLabel={t("claw.settings.recommended")}
        onChange={(next) => (next === "full" ? setConfirming(true) : onChange("sandbox"))}
        options={[
          {
            value: "sandbox",
            label: t("claw.settings.access.sandbox"),
            description: t("claw.settings.access.hint"),
            recommended: true,
          },
          {
            value: "full",
            label: t("claw.settings.access.full"),
            description: allowed ? undefined : t("claw.settings.access.fullDisabled"),
            disabled: !allowed,
          },
        ]}
      />
      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <AlertDialogContent className="gap-5 p-7 ring-0 data-[size=default]:sm:max-w-[calc(500px*var(--ui-space-scale,1))]">
          <AlertDialogHeader className="gap-2">
            <AlertDialogTitle className="flex items-center gap-2.5">
              <ShieldAlertGlyph className="size-5 shrink-0" strokeWidth={2} />
              {t("claw.settings.access.confirmTitle", { name })}
            </AlertDialogTitle>
            <AlertDialogDescription className="text-pretty leading-relaxed" data-claw-full-access="">
              {t("claw.settings.access.confirmBody")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter className="mt-1">
            <AlertDialogCancel variant="muted">{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                setConfirming(false);
                onChange("full");
              }}
            >
              {t("claw.settings.access.confirmButton")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
