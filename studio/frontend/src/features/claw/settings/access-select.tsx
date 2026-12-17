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
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useFullAccessAllowed } from "@/features/auth";
import { useT } from "@/i18n";
import { ShieldAlertGlyph } from "@/lib/shield-alert-icon";
import { BARE_SELECT } from "./settings-ui";

/** Where the claw's tools run; full access only after a confirmation that says what it reaches. */
export function ClawAccessSelect({
  value,
  onChange,
  disabled,
}: {
  value: "sandbox" | "full";
  onChange: (value: "sandbox" | "full") => void;
  disabled?: boolean;
}): ReactElement {
  const t = useT();
  const allowed = useFullAccessAllowed();
  const [confirming, setConfirming] = useState(false);
  return (
    <>
      <Select
        value={value}
        disabled={disabled}
        onValueChange={(next) => (next === "full" ? setConfirming(true) : onChange("sandbox"))}
      >
        <SelectTrigger className={BARE_SELECT} aria-label={t("claw.settings.access.label")}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end">
          <SelectItem value="sandbox">{t("claw.settings.access.sandbox")}</SelectItem>
          <SelectItem value="full" disabled={!allowed}>
            {t("claw.settings.access.full")}
          </SelectItem>
        </SelectContent>
      </Select>
      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <AlertDialogContent className="gap-5 p-7 ring-0 data-[size=default]:sm:max-w-[calc(500px*var(--ui-space-scale,1))]">
          <AlertDialogHeader className="gap-2">
            <AlertDialogTitle className="flex items-center gap-2.5">
              <ShieldAlertGlyph className="size-5 shrink-0" strokeWidth={2} />
              {t("permissionMenu.fullAccess.title")}
            </AlertDialogTitle>
            <AlertDialogDescription className="text-pretty leading-relaxed">
              {t("permissionMenu.fullAccess.description")}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <p className="rounded-xl bg-destructive/8 px-4 py-3 text-ui-13 leading-relaxed text-foreground">
            {t("claw.settings.access.fullWarning")}
          </p>
          <AlertDialogFooter className="mt-1">
            <AlertDialogCancel variant="muted">{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                setConfirming(false);
                onChange("full");
              }}
            >
              {t("permissionMenu.fullAccess.confirm")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );
}
