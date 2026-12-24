// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DiagnosticsCopyActions } from "@/components/tauri/diagnostics-copy-actions";
import { LogDetails } from "@/components/tauri/log-details";
import {
  AlertDialog,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import type { UpdateStatus } from "@/hooks/use-tauri-update";
import { useT } from "@/i18n";
import { desktopUpdatePercent } from "@/lib/desktop-update-progress";
import type { CopySupportDiagnosticsResult } from "@/lib/tauri-diagnostics";

import { useEffect, useRef } from "react";

interface UpdatePopupProps {
  status: UpdateStatus;
  logs: string[];
  progress: number;
  // An engine update is installing alongside this one.
  withEngines?: boolean;
  error: string | null;
  onRetry: () => void;
  onSkipRestart: () => void;
  onCopyDiagnostics: () => Promise<CopySupportDiagnosticsResult>;
}

/** The server is stopped, so the page behind is only to look at. */
export function UpdatePopup({
  status,
  logs,
  progress,
  withEngines = false,
  error,
  onRetry,
  onSkipRestart,
  onCopyDiagnostics,
}: UpdatePopupProps) {
  const t = useT();
  const popup = useRef<HTMLDivElement>(null);
  const interrupted = useRef<HTMLElement | null>(null);
  // A click on the page behind takes focus from the popup, and a shortcut pressed then would open
  // its window underneath. F11 only toggles full screen.
  useEffect(() => {
    const keepKeys = (event: KeyboardEvent) => {
      if (event.key === "F11" || popup.current?.contains(event.target as Node))
        return;
      event.stopImmediatePropagation();
      popup.current?.focus();
    };
    window.addEventListener("keydown", keepKeys, true);
    return () => window.removeEventListener("keydown", keepKeys, true);
  }, []);
  const failed = status === "error";
  const percent = desktopUpdatePercent(status, logs, progress);

  return (
    <AlertDialog open={true}>
      <AlertDialogContent
        ref={popup}
        data-testid="tauri-update-popup"
        // Above a window the update started over, which stays open with its text.
        overlayClassName="z-60"
        className="z-60 gap-0 rounded-[20px] p-5 shadow-[0_8px_28px_-6px_rgba(0,0,0,0.24)] dark:bg-card dark:shadow-[0_12px_36px_-8px_rgba(0,0,0,0.7)] sm:max-w-[calc(420px*var(--ui-space-scale,1))]!"
        onEscapeKeyDown={(event) => event.preventDefault()}
        onKeyDown={(event) => {
          if (event.key !== "F11") event.stopPropagation();
        }}
        onOpenAutoFocus={(event) => {
          interrupted.current = document.activeElement as HTMLElement | null;
          event.preventDefault();
          (event.currentTarget as HTMLElement).focus();
        }}
        // Radix returns focus only to a trigger, and this has none.
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          interrupted.current?.focus();
        }}
      >
        <AlertDialogTitle className="font-heading font-semibold leading-tight">
          {failed
            ? t("desktopUpdate.failed")
            : withEngines
              ? t("desktopUpdate.updatingUnslothAndBackend")
              : t("desktopUpdate.installing")}
        </AlertDialogTitle>
        <AlertDialogDescription className="mt-1 break-words text-ui-13">
          {failed
            ? (error ?? t("desktopUpdate.failedDetail"))
            : t("desktopUpdate.restartWhenDone")}
        </AlertDialogDescription>
        {failed ? (
          <>
            <DiagnosticsCopyActions
              compact={true}
              onCopyDiagnostics={onCopyDiagnostics}
            >
              <Button variant="muted" size="sm" onClick={onSkipRestart}>
                {t("desktopUpdate.skipRestart")}
              </Button>
              <Button variant="primary" size="sm" onClick={onRetry}>
                {t("desktopStartup.retry")}
              </Button>
            </DiagnosticsCopyActions>
            <LogDetails
              showLabel={t("desktopStartup.details.showUpdate")}
              hideLabel={t("desktopStartup.details.hideUpdate")}
              lines={logs}
            />
          </>
        ) : (
          <div className="mt-3.5 flex items-center gap-4">
            <Progress
              value={percent}
              aria-label={t("desktopUpdate.installing")}
              className="h-2 min-w-0 flex-1 bg-[color-mix(in_oklab,var(--foreground)_calc(12%*var(--contrast-wash-gain,1)),transparent)]"
              indicatorClassName="rounded-full bg-primary duration-500 ease-out motion-reduce:transition-none"
            />
            <span
              aria-hidden="true"
              className="min-w-[4ch] text-right text-ui-13 font-medium tabular-nums text-muted-foreground"
            >
              {percent}%
            </span>
          </div>
        )}
      </AlertDialogContent>
    </AlertDialog>
  );
}
