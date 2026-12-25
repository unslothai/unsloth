// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Alert02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { npuGpuFaster } from "./api";
import type { NpuCatalog } from "./use-npu-catalog";

export function NpuGpuHint({
  catalog,
  className,
}: {
  catalog: NpuCatalog;
  className?: string;
}) {
  const t = useT();
  if (!npuGpuFaster(catalog.status)) return null;
  return (
    <p
      data-testid="npu-gpu-hint"
      className={cn("text-xs text-muted-foreground", className)}
    >
      {t("composerModelPicker.npu.setup.gpuFaster")}
    </p>
  );
}

export function NpuSetupNotice({ catalog }: { catalog: NpuCatalog }) {
  const t = useT();
  const { status, ready, models, listError } = catalog;
  const problems = status.validation?.problems ?? [];
  const setUp = ready && status.runtime_installed;
  return (
    <div
      data-testid="npu-setup-notice"
      className="flex flex-col gap-2 px-2.5 pb-2 text-xs"
    >
      {setUp ? (
        <p className="text-muted-foreground">{t("composerModelPicker.npu.setup.ready")}</p>
      ) : (
        <NpuEnableCard catalog={catalog} />
      )}
      <NpuGpuHint catalog={catalog} />
      {status.error || problems.length > 0 ? (
        <div className="flex gap-2 rounded-lg bg-destructive/10 p-2.5 text-destructive">
          <HugeiconsIcon
            icon={Alert02Icon}
            className="mt-0.5 size-3.5 shrink-0"
          />
          <div className="flex flex-col gap-1">
            <span>{status.error ?? problems.join(" ")}</span>
            {status.help_url ? (
              <a
                href={status.help_url}
                target="_blank"
                rel="noreferrer"
                className="underline underline-offset-2"
              >
                {t("composerModelPicker.npu.setup.driverSetup")}
              </a>
            ) : null}
          </div>
        </div>
      ) : null}
      {listError && listError !== status.error ? (
        <p className="text-destructive">{listError}</p>
      ) : null}
      {setUp && !models && !listError ? (
        <div className="flex justify-center py-2">
          <Spinner className="size-3.5 text-muted-foreground" />
        </div>
      ) : null}
    </div>
  );
}

function NpuEnableCard({ catalog }: { catalog: NpuCatalog }) {
  const t = useT();
  const { status, enabling, enable } = catalog;
  const action =
    status.state === "failed"
      ? t("composerModelPicker.hubFailure.tryAgain")
      : status.runtime_installed
        ? t("composerModelPicker.npu.setup.startRuntime")
        : t("composerModelPicker.npu.setup.enable");
  return (
    <div className="flex flex-col gap-2 rounded-lg bg-muted/50 p-3">
      <p className="font-medium text-foreground">{t("composerModelPicker.npu.setup.title")}</p>
      <p className="text-muted-foreground">{t("composerModelPicker.npu.setup.body")}</p>
      <div className="flex items-center justify-between gap-3">
        <span className="text-muted-foreground">
          {status.runtime_installed
            ? t("composerModelPicker.npu.setup.finishHint")
            : t("composerModelPicker.npu.setup.oneTimeHint")}
        </span>
        <Button size="sm" onClick={() => void enable()} disabled={enabling}>
          {enabling ? <Spinner className="size-3.5" /> : null}
          {action}
        </Button>
      </div>
    </div>
  );
}
