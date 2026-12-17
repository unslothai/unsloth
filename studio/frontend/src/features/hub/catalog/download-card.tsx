// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ReactNode, useEffect } from "react";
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
import { Spinner } from "@/components/ui/spinner";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Settings01Icon, TrashIcon } from "@/lib/hugeicons-derived";
import {
  Refresh01Icon,
  Download01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  DownloadProgressBar,
  type DownloadJob,
  type DownloadJobProgress,
} from "../download-manager";
import {
  type DownloadStopMode,
  DownloadStopIndicator,
} from "./download-cancel-indicator";
import { TransportConflictDialog } from "./transport-conflict-dialog";
import {
  downloadActionAriaLabel,
  downloadActionLabel,
} from "./use-download-card-state";
import { PlayIcon } from "@/lib/play-icon";

export function useConfigureIntent(
  intent: number | undefined,
  configure: (() => void) | null,
): void {
  const ready = configure !== null;
  // biome-ignore lint/correctness/useExhaustiveDependencies: fires on a new intent or readiness, not each render's closure
  useEffect(() => {
    if (intent && configure) configure();
  }, [intent, ready]);
}

export function DownloadCard({
  job,
  progress,
  children,
  dialogs,
  footer,
}: {
  job: DownloadJob;
  progress: DownloadJobProgress | null;
  children: ReactNode;
  dialogs?: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <>
      <div className="hub-download-card">
        <div className="group/dl flex items-center">{children}</div>
        {progress && (
          <div className="px-3">
            <DownloadProgressBar
              progress={progress}
              bytesPerSec={job.bytesPerSec}
              cancelling={job.cancelling}
              etaSeconds={job.etaSeconds}
            />
          </div>
        )}
        {footer}
      </div>
      <TransportConflictDialog
        conflict={job.transportConflict}
        onCancel={job.cancelConflict}
        onKeepTransport={job.resumeConflict}
        onSwitchTransport={job.restartConflict}
      />
      {dialogs}
    </>
  );
}

export function CardDivider() {
  return (
    <div
      aria-hidden="true"
      className="ml-1 mr-0 h-5 w-px shrink-0 bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] opacity-100 transition-opacity duration-150 group-hover/dl:opacity-0 dark:bg-[rgb(255_255_255_/_calc(0.04*var(--contrast-wash-gain,1)))]"
    />
  );
}

export function ModelRunActionButton({
  label,
  onClick,
  loading = false,
  onConfigure,
}: {
  label: string;
  onClick: () => void;
  loading?: boolean;
  onConfigure?: () => void;
}) {
  return (
    <>
      {onConfigure && (
        <ModelConfigureActionButton disabled={loading} onClick={onConfigure} />
      )}
      <ModelRunButton label={label} onClick={onClick} loading={loading} />
    </>
  );
}

function ModelConfigureActionButton({
  disabled,
  onClick,
}: {
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label="Edit default config"
          disabled={disabled}
          onClick={onClick}
          data-hub-configure-action=""
          className="ml-1 inline-flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground disabled:cursor-wait disabled:opacity-60 dark:hover:bg-[rgb(255_255_255_/_calc(0.08*var(--contrast-wash-gain,1)))]"
        >
          <HugeiconsIcon
            icon={Settings01Icon}
            strokeWidth={1.75}
            className="size-[calc(18px*var(--ui-space-scale,1))]"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" sideOffset={4}>
        Edit default config
      </TooltipContent>
    </Tooltip>
  );
}

function ModelRunButton({
  label,
  onClick,
  loading,
}: {
  label: string;
  onClick: () => void;
  loading: boolean;
}) {
  return (
    <button
      type="button"
      aria-label={loading ? `${label}. Opening configuration.` : label}
      aria-busy={loading}
      disabled={loading}
      onClick={onClick}
      className="hub-run-action-btn"
    >
      {loading ? (
        <>
          <Spinner />
          Opening…
        </>
      ) : (
        <>
          <PlayIcon strokeWidth={2} className="[&_path]:fill-current" />
          <span className="hub-run-action-label">Run</span>
        </>
      )}
    </button>
  );
}

export function CardDeleteButton({
  label,
  onClick,
}: {
  label: string;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={label}
          onClick={(e) => {
            e.stopPropagation();
            onClick();
          }}
          className="inline-flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 transition-[opacity,background-color,color] duration-150 hover:bg-rose-500/10 hover:text-rose-600 focus-visible:opacity-100 group-hover/dl:opacity-100 dark:hover:bg-rose-500/15 dark:hover:text-rose-400"
        >
          <HugeiconsIcon
            icon={TrashIcon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" sideOffset={4}>
        Delete from device
      </TooltipContent>
    </Tooltip>
  );
}

export function CardUpdateButton({
  label,
  onClick,
  emphasized = false,
}: {
  label: string;
  onClick: () => void;
  /** Shows a tinted amber "update available" pill instead of the quiet icon. */
  emphasized?: boolean;
}) {
  if (emphasized) {
    return (
      <Tooltip>
        <TooltipTrigger asChild>
          <button
            type="button"
            aria-label={label}
            onClick={(e) => {
              e.stopPropagation();
              onClick();
            }}
            className="inline-flex h-7 shrink-0 cursor-pointer items-center gap-1.5 rounded-full bg-amber-500/[0.07] pl-2 pr-2.5 text-ui-12 font-medium text-amber-800/90 transition-colors duration-150 hover:bg-amber-500/[0.12] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-amber-500/25 dark:bg-amber-400/[0.08] dark:text-amber-200/85 dark:hover:bg-amber-400/[0.16]"
          >
            <HugeiconsIcon
              icon={Refresh01Icon}
              strokeWidth={2}
              className="size-3.5"
            />
            Update
          </button>
        </TooltipTrigger>
        <TooltipContent side="top" sideOffset={4}>
          A newer version is available on Hugging Face
        </TooltipContent>
      </Tooltip>
    );
  }
  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={label}
          onClick={(e) => {
            e.stopPropagation();
            onClick();
          }}
          className="inline-flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground opacity-0 transition-[opacity,background-color,color] duration-150 hover:bg-amber-500/10 hover:text-amber-600 focus-visible:opacity-100 group-hover/dl:opacity-100 dark:hover:bg-amber-500/15 dark:hover:text-amber-400"
        >
          <HugeiconsIcon
            icon={Refresh01Icon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" sideOffset={4}>
        Update from Hugging Face
      </TooltipContent>
    </Tooltip>
  );
}

export function DownloadActionButton({
  downloading,
  cancelling,
  loading = false,
  isPartial = false,
  partialResumable = false,
  stopMode = "cancel",
  progressPercent = null,
  disabled,
  onClick,
  className,
}: {
  downloading: boolean;
  cancelling: boolean;
  loading?: boolean;
  isPartial?: boolean;
  partialResumable?: boolean;
  stopMode?: DownloadStopMode;
  progressPercent?: number | null;
  disabled: boolean;
  onClick: () => void;
  className?: string;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      aria-label={downloadActionAriaLabel(downloading, cancelling, stopMode)}
      className={cn(
        "hub-action-btn w-28",
        (loading || cancelling) && "opacity-70",
        downloading &&
          !cancelling &&
          "hover:bg-rose-500/10 hover:text-rose-600 dark:hover:text-rose-400",
        className,
      )}
    >
      {cancelling ? (
        <span className="inline-flex items-center gap-2 text-muted-foreground">
          <Spinner />
          Cancelling…
        </span>
      ) : downloading ? (
        <>
          <DownloadStopIndicator mode={stopMode} />
          {progressPercent != null ? `${progressPercent}%` : null}
        </>
      ) : loading ? (
        <>
          <Spinner />
          Loading…
        </>
      ) : (
        <>
          <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} />
          {downloadActionLabel(isPartial, partialResumable)}
        </>
      )}
    </button>
  );
}

export function DeleteConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  deleting,
  blocked = false,
  onConfirm,
  alternate,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: ReactNode;
  deleting: boolean;
  /** Another installed model needs these files. Confirming would 400, so do not offer it. */
  blocked?: boolean;
  onConfirm: () => void;
  /** Shown in place of the disabled Delete when blocked: delete the models that need these files too. */
  alternate?: { button: string; hint: string; onConfirm: () => void } | null;
}) {
  const t = useT();
  const offerAlternate = blocked && Boolean(alternate);
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent size="sm">
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>
            {description}
            {offerAlternate && (
              <span className="mt-2 block text-ui-12p5 text-foreground" data-testid="delete-with-users-hint">
                {alternate!.hint}
              </span>
            )}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={deleting}>
            {t("common.cancel")}
          </AlertDialogCancel>
          <AlertDialogAction
            variant="destructive"
            disabled={deleting || (blocked && !offerAlternate)}
            onClick={(e) => {
              e.preventDefault();
              if (offerAlternate) alternate!.onConfirm();
              else onConfirm();
            }}
          >
            {deleting
              ? t("composerModelPicker.hubDialogs.deleting")
              : offerAlternate
                ? alternate!.button
                : t("common.delete")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

export function UpdateConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  updating,
  onConfirm,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description: ReactNode;
  updating: boolean;
  onConfirm: () => void;
}) {
  const t = useT();
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent size="sm">
        <AlertDialogHeader>
          <AlertDialogTitle>{title}</AlertDialogTitle>
          <AlertDialogDescription>{description}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={updating}>
            {t("common.cancel")}
          </AlertDialogCancel>
          <AlertDialogAction
            variant="default"
            disabled={updating}
            onClick={(e) => {
              e.preventDefault();
              onConfirm();
            }}
          >
            {updating ? t("composerModelPicker.hubDialogs.updating") : t("composerModelPicker.rowMenu.update")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
