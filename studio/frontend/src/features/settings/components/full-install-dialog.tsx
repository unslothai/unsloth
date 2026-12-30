// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { usePlatformStore } from "@/config/env";
import { isServedByMlx } from "@/features/model-picker/model-config/per-model-config";
import { fullInstallCommand } from "@/hooks/tauri-repair-context";
import { useFullInstallUpgrade } from "@/hooks/use-full-install-upgrade";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import type { PyTorchModelPick } from "@/lib/full-install-prompt";
import { type ReactElement, useState } from "react";
import { CommandBlock } from "./agent-command-block";
import { SettingsRow } from "./settings-row";

export function FullInstallDialog({
  open,
  model,
  onOpenChange,
  onConfirm,
}: {
  open: boolean;
  model?: PyTorchModelPick;
  onOpenChange: (open: boolean) => void;
  onConfirm: () => void;
}): ReactElement {
  const t = useT();
  const cpuTraining = usePlatformStore((s) => s.cpuTraining);
  const deviceType = usePlatformStore((s) => s.deviceType);
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>
            {t(
              model
                ? "settings.general.fullInstall.modelTitle"
                : "settings.general.fullInstall.confirmTitle",
            )}
          </DialogTitle>
          <DialogDescription>
            {t(
              model
                ? model.useGguf
                  ? "settings.general.fullInstall.modelDescription"
                  : "settings.general.fullInstall.modelDescriptionNoGguf"
                : cpuTraining
                  ? "settings.general.fullInstall.confirmDescriptionCpu"
                  : "settings.general.fullInstall.confirmDescription",
            )}
          </DialogDescription>
        </DialogHeader>
        {!isTauri && (
          <div className="grid min-w-0 gap-2">
            <p className="text-sm text-muted-foreground">
              {t("settings.general.fullInstall.runCommand")}
            </p>
            <CommandBlock command={fullInstallCommand(deviceType)} />
          </div>
        )}
        <DialogFooter>
          {model?.useGguf && (
            <Button
              variant="outline"
              onClick={() => {
                onOpenChange(false);
                model.useGguf?.();
              }}
            >
              {t("settings.general.fullInstall.useGguf")}
            </Button>
          )}
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            {t(isTauri ? "common.cancel" : "common.close")}
          </Button>
          {isTauri && (
            <Button
              variant="dark"
              onClick={() => {
                // Closed first, or it would sit on top of the progress screen.
                onOpenChange(false);
                onConfirm();
              }}
            >
              {t(
                model
                  ? "settings.general.fullInstall.installPyTorch"
                  : "settings.general.fullInstall.confirmAction",
              )}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}

export function DesktopInstallTypeControl(): ReactElement | null {
  const t = useT();
  const controller = useFullInstallUpgrade();
  const cpuTraining = usePlatformStore((s) => s.cpuTraining);
  const servesMlx = useServesMlx();
  const [confirmOpen, setConfirmOpen] = useState(false);
  if (!controller) return null;

  return (
    <>
      <SettingsRow
        label={t("settings.general.fullInstall.label")}
        description={t(
          cpuTraining
            ? "settings.general.fullInstall.descriptionCpu"
            : servesMlx
              ? "settings.general.fullInstall.descriptionMlx"
              : "settings.general.fullInstall.description",
        )}
      >
        <Button size="sm" onClick={() => setConfirmOpen(true)}>
          {t("settings.general.fullInstall.action")}
        </Button>
      </SettingsRow>
      <FullInstallDialog
        open={confirmOpen}
        onOpenChange={setConfirmOpen}
        onConfirm={() => void controller.upgradeToFull()}
      />
    </>
  );
}

function useServesMlx(): boolean {
  return usePlatformStore((s) =>
    isServedByMlx(false, s.deviceType, s.chatOnlyReason, s.mlxInference),
  );
}
