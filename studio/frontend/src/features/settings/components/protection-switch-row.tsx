// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { type ReactNode, useState } from "react";
import { SettingsRow } from "./settings-row";

/** A protection: turning it off asks first, turning it on does not. */
export function ProtectionSwitchRow({
  label,
  description,
  checked,
  disabled,
  onChange,
  offTitle,
  offDescription,
  below,
}: {
  label: string;
  description: ReactNode;
  checked: boolean;
  disabled?: boolean;
  onChange: (on: boolean) => void;
  offTitle: string;
  offDescription: string;
  below?: ReactNode;
}) {
  const t = useT();
  const [asking, setAsking] = useState(false);
  return (
    <SettingsRow label={label} description={description} below={below}>
      <Switch
        aria-label={label}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(on) => (on ? onChange(true) : setAsking(true))}
      />
      <AlertDialog open={asking} onOpenChange={setAsking}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{offTitle}</AlertDialogTitle>
            <AlertDialogDescription>{offDescription}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={() => onChange(false)}>
              {t("settings.sandbox.turnOff")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </SettingsRow>
  );
}
