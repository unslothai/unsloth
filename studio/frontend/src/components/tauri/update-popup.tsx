// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { DiagnosticsCopyActions } from "@/components/tauri/diagnostics-copy-actions";
import { isFollowingTail } from "@/components/tauri/log-follow";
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
import {
  desktopUpdatePercent,
  readableUpdateLog,
} from "@/lib/desktop-update-progress";
import type { CopySupportDiagnosticsResult } from "@/lib/tauri-diagnostics";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";

import {
  type CSSProperties,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";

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

/** Stays on the newest line until scrolled up. */
function LogTail({ text, className }: { text: string; className: string }) {
  const log = useRef<HTMLPreElement>(null);
  const following = useRef(true);
  // biome-ignore lint/correctness/useExhaustiveDependencies: new text is what there is to follow
  useLayoutEffect(() => {
    if (following.current) log.current?.scrollTo(0, log.current.scrollHeight);
  }, [text]);
  return (
    <pre
      ref={log}
      onScroll={(event) => {
        following.current = isFollowingTail(event.currentTarget);
      }}
      className={cn(
        "log-details-log max-h-40 overflow-auto whitespace-pre-wrap wrap-anywhere px-4 pt-3 font-sans leading-relaxed text-muted-foreground",
        // Lines fade out under the panel's edge rather than being cut by it.
        "mask-[linear-gradient(to_bottom,transparent,black_20px)]",
        className,
      )}
    >
      {text}
    </pre>
  );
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
  const [detailsOpen, setDetailsOpen] = useState(false);
  const percent = desktopUpdatePercent(status, logs, progress);

  return (
    <AlertDialog open={true}>
      <AlertDialogContent
        ref={popup}
        data-testid="tauri-update-popup"
        // Above a window the update started over, which stays open with its text.
        overlayClassName="z-60"
        className="z-60 gap-0 rounded-[28px] p-6 sm:p-9 shadow-[0_24px_64px_-16px_rgba(0,0,0,0.32)] dark:bg-card dark:shadow-[0_24px_64px_-12px_rgba(0,0,0,0.8)] sm:max-w-[calc(460px*var(--ui-space-scale,1))]!"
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
        <div className="flex items-baseline justify-between gap-4">
          <AlertDialogTitle className="min-w-0 font-heading font-semibold leading-tight">
            {failed
              ? t("desktopUpdate.failed")
              : withEngines
                ? t("desktopUpdate.updatingUnslothAndBackend")
                : t("desktopUpdate.installing")}
          </AlertDialogTitle>
          {!failed && (
            <span
              aria-hidden="true"
              className="shrink-0 font-heading text-ui-13 font-semibold tabular-nums text-muted-foreground"
            >
              {percent}%
            </span>
          )}
        </div>
        <AlertDialogDescription className="mt-1.5 break-words text-ui-13">
          {failed
            ? (error ?? t("desktopUpdate.failedDetail"))
            : t("desktopUpdate.restartWhenDone")}
        </AlertDialogDescription>
        {!failed && (
          <Progress
            value={percent}
            aria-label={t("desktopUpdate.installing")}
            style={{ "--filled": `${percent}%` } as CSSProperties}
            className="mt-6 h-2 bg-[color-mix(in_oklab,var(--foreground)_calc(12%*var(--contrast-wash-gain,1)),transparent)]"
            // Sized, not slid into view as the shared bar is, so the whole gradient shows at any percent.
            indicatorClassName="w-(--filled)! flex-none transform-none! rounded-full bg-primary supports-[color:oklch(from_white_l_c_h)]:bg-[linear-gradient(90deg_in_oklch,oklch(from_var(--primary)_calc(l-0.04)_c_h),oklch(from_var(--primary)_calc(l+0.11)_calc(c*1.1)_calc(h-12)))] transition-[width] duration-500 ease-out motion-reduce:transition-none"
          />
        )}
        <div
          className={cn(
            "flex flex-wrap items-center justify-end gap-1",
            failed ? "mt-6" : "mt-3",
            !failed && !detailsOpen && "-mb-3",
          )}
        >
          <Button
            variant="ghost"
            size="sm"
            aria-expanded={detailsOpen}
            aria-controls="update-details"
            onClick={() => setDetailsOpen((open) => !open)}
            className="-ml-3 mr-auto gap-0.5 text-xs font-normal text-muted-foreground aria-expanded:bg-transparent aria-expanded:text-muted-foreground"
          >
            {detailsOpen
              ? t("desktopStartup.details.hideUpdate")
              : t("desktopStartup.details.showUpdate")}
            <HugeiconsIcon
              icon={ChevronRightStandardIcon}
              aria-hidden="true"
              strokeWidth={1.5}
              className={cn(
                "size-3.5 transition-transform duration-200 motion-reduce:transition-none",
                detailsOpen && "rotate-90",
              )}
            />
          </Button>
          {failed && (
            <div className="flex flex-wrap items-center justify-end gap-1">
              <Button variant="ghost" size="sm" onClick={onSkipRestart}>
                {t("desktopUpdate.skipRestart")}
              </Button>
              <Button variant="primary" size="sm" onClick={onRetry}>
                {t("desktopStartup.retry")}
              </Button>
            </div>
          )}
        </div>
        {detailsOpen && (
          <div
            id="update-details"
            className="log-details mt-4 min-w-0 rounded-2xl bg-muted/50 dark:bg-background/50"
          >
            {logs.length > 0 && (
              <LogTail
                text={(failed ? logs : readableUpdateLog(logs)).join("\n")}
                // A failure is read for its exact output.
                className={
                  failed ? "font-mono text-ui-10" : "text-ui-11p5 tabular-nums"
                }
              />
            )}
            {failed ? (
              <DiagnosticsCopyActions
                compact={true}
                onCopyDiagnostics={onCopyDiagnostics}
              />
            ) : (
              <div className="h-3" />
            )}
          </div>
        )}
      </AlertDialogContent>
    </AlertDialog>
  );
}
