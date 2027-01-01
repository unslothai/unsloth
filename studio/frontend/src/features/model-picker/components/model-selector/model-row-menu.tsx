// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Condensed row actions so pin, update and delete do not grow into an icon strip.

import "@/i18n/en/surfaces";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { revealCachedModel } from "@/features/chat";
import {
  DeleteConfirmDialog,
  DeleteImpactSummary,
  ForeignFilesNote,
  LocalDeletePlanSummary,
  UpdateConfirmDialog,
  deleteConfirmGate,
  listedDependents,
  localKeptLine,
  type CachedCopyInfo,
  type LocalDeleteResult,
  ggufVariantsMatch,
  subscribeJobListeners,
  useDeleteImpact,
  useLocalDeletePlan,
} from "@/features/hub";
import { useRevealLabel } from "@/features/library";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { RefreshGlyph } from "@/lib/refresh-icon";
import { TrashIcon } from "@/lib/hugeicons-derived";
import {
  MoreVerticalIcon,
  StarIcon,
  StarOffIcon,
  Undo02Icon,
} from "@hugeicons/core-free-icons";
import { Folder01Icon } from "@/lib/folder-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactNode,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  forgetRunSettings,
  useHasRememberedRunSettings,
} from "../../model-config/remembered-run-settings";
import type { ModelPickTarget } from "./types";

/** Rendered under the pin and above cache/update, so delete stays last. */
export interface ModelRowMenuItem {
  key: string;
  label: string;
  icon: ReactNode;
  onSelect: () => void;
  disabled?: boolean;
  /** Listed in red under Delete. */
  destructive?: boolean;
}

interface ModelRowMenuPin {
  pinned: boolean;
  pinLabel: string;
  unpinLabel: string;
  onToggle: () => void;
}

interface ModelRowMenuUpdate {
  title: string;
  description: ReactNode;
  repoId: string;
  variant?: string | null;
  disabled?: boolean;
  onConfirm: () => Promise<void> | void;
  onUpdated?: () => void;
}

interface ModelRowMenuDelete {
  title: string;
  description: ReactNode;
  /** Lets the delete dialog state what it reclaims and what shared assets remain. */
  impact?: { repoId: string; variant?: string | null; cachePath?: string | null };
  /** A model outside the Hugging Face cache: the dialog says which files go and which stay. */
  local?: { path: string; id?: string };
  trainedPath?: string;
  successMessage: string;
  /** Only leaves the list: the button says Remove, as nothing is deleted. */
  keepsFiles?: boolean;
  disabled?: boolean;
  /** `together`: the dependents the dialog listed; pass them on to `deleteCachedModel`. */
  onConfirm: (together: CachedCopyInfo[]) => Promise<LocalDeleteResult | void> | void;
  onDeleted?: () => void;
}

interface ModelRowMenuCachePath {
  repoId: string;
  variant?: string;
  path?: string | null;
}

export function ModelRowMenu({
  ariaLabel,
  buttonClassName,
  iconClassName,
  cachePath,
  onReveal,
  pin,
  items,
  runSettings,
  update,
  del,
  details,
  contentClassName,
}: {
  contentClassName?: string;
  details?: ReactNode;
  ariaLabel: string;
  buttonClassName?: string;
  iconClassName?: string;
  cachePath?: ModelRowMenuCachePath;
  onReveal?: () => Promise<void>;
  pin?: ModelRowMenuPin;
  items?: readonly ModelRowMenuItem[];
  runSettings?: ModelPickTarget;
  update?: ModelRowMenuUpdate;
  del?: ModelRowMenuDelete;
}) {
  const t = useT();
  const destructiveItems = items?.filter((item) => item.destructive) ?? [];
  // Null unless the owner is on the backend's own machine with a file manager.
  const revealLabel = useRevealLabel();
  const [deleteOpen, setDeleteOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const deleteImpact = useDeleteImpact(
    deleteOpen && Boolean(del?.impact),
    del?.impact?.repoId ?? "",
    del?.impact?.variant,
    del?.impact?.cachePath,
  );
  const localPlan = useLocalDeletePlan(deleteOpen, del?.local?.path, del?.local?.id);
  const [updateOpen, setUpdateOpen] = useState(false);
  const [asked, setAsked] = useState({ del: false, update: false });
  if ((deleteOpen && !asked.del) || (updateOpen && !asked.update)) {
    setAsked({ del: asked.del || deleteOpen, update: asked.update || updateOpen });
  }

  const onUpdatedRef = useRef(update?.onUpdated);
  useEffect(() => {
    onUpdatedRef.current = update?.onUpdated;
  }, [update?.onUpdated]);
  const updateRepoId = update?.repoId;
  const updateVariant = update?.variant ?? null;
  useEffect(() => {
    if (!updateRepoId) return;
    return subscribeJobListeners("model", updateRepoId, {
      onComplete: (completedVariant) => {
        const matches = updateVariant
          ? ggufVariantsMatch(completedVariant, updateVariant)
          : !completedVariant;
        if (matches) onUpdatedRef.current?.();
      },
    });
  }, [updateRepoId, updateVariant]);

  const onDeleteConfirm = del?.onConfirm;
  const onDeleted = del?.onDeleted;
  const deleteSuccessMessage = del?.successMessage;
  const handleDeleteConfirm = useCallback(async () => {
    if (!onDeleteConfirm) return;
    setDeleting(true);
    try {
      const result = await onDeleteConfirm(listedDependents(deleteImpact));
      if (deleteSuccessMessage) {
        toast.success(deleteSuccessMessage, { description: localKeptLine(result ?? {}) });
      }
      onDeleted?.();
      setDeleteOpen(false);
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : t("composerModelPicker.rowMenu.deleteFailed"),
      );
    } finally {
      setDeleting(false);
    }
  }, [deleteImpact, onDeleteConfirm, onDeleted, deleteSuccessMessage, t]);

  const onUpdateConfirm = update?.onConfirm;
  const handleUpdateConfirm = useCallback(() => {
    // The Downloads panel owns progress and cancel; only a failure to start toasts.
    void Promise.resolve()
      .then(onUpdateConfirm)
      .catch((err) => {
        toast.error(
          err instanceof Error ? err.message : t("composerModelPicker.rowMenu.updateFailed"),
        );
      });
    setUpdateOpen(false);
  }, [onUpdateConfirm, t]);

  const cachePathRepoId = cachePath?.repoId;
  const cachePathVariant = cachePath?.variant;
  const cachePathPath = cachePath?.path;
  const handleReveal = useCallback(() => {
    const reveal = onReveal
      ? onReveal()
      : cachePathRepoId
        ? revealCachedModel(cachePathRepoId, cachePathVariant, cachePathPath)
        : null;
    reveal?.catch((err) => {
      toast.error(
        err instanceof Error ? err.message : t("composerModelPicker.rowMenu.revealFailed"),
      );
    });
  }, [onReveal, cachePathRepoId, cachePathVariant, cachePathPath, t]);

  const hasSavedRunSettings = useHasRememberedRunSettings(runSettings ?? null);
  const handleResetRunSettings = useCallback(() => {
    if (!runSettings) return;
    const undo = forgetRunSettings(runSettings);
    if (!undo) {
      toast.error(t("composerModelPicker.rowMenu.resetFailed"));
      return;
    }
    toast.success(t("composerModelPicker.rowMenu.resetDone", { name: runSettings.displayName }), {
      description: t("composerModelPicker.rowMenu.resetDoneHint"),
      // Longer than a status toast: this one carries the only way back.
      duration: 10000,
      action: {
        label: t("composerModelPicker.rowMenu.undo"),
        onClick: () => {
          if (!undo()) toast.error(t("composerModelPicker.rowMenu.restoreFailed"));
        },
      },
    });
  }, [runSettings, t]);

  const canReveal = Boolean(revealLabel && (cachePath || onReveal));
  if (
    !pin &&
    !update &&
    !del &&
    !canReveal &&
    !items?.length &&
    !hasSavedRunSettings
  )
    return null;

  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            onClick={(e) => e.stopPropagation()}
            aria-label={ariaLabel}
            className={cn(
              "flex size-5 shrink-0 items-center justify-center rounded-md text-muted-foreground/80 transition-colors hover:bg-[rgb(0_0_0_/_calc(0.05*var(--contrast-wash-gain,1)))] hover:text-foreground dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]",
              buttonClassName,
            )}
          >
            <HugeiconsIcon
              icon={MoreVerticalIcon}
              strokeWidth={1.75}
              className={cn("size-3.5", iconClassName)}
            />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          side="bottom"
          align="end"
          sideOffset={2}
          className={cn(
            "unsloth-plus-menu menu-flat-destructive",
            details ? "w-60" : "w-48",
            contentClassName,
          )}
        >
          {details ? (
            <>
              {details}
              <DropdownMenuSeparator />
            </>
          ) : null}
          {pin && (
            <DropdownMenuItem
              onSelect={(e) => {
                e.stopPropagation();
                pin.onToggle();
              }}
            >
              <HugeiconsIcon
                icon={pin.pinned ? StarOffIcon : StarIcon}
                strokeWidth={1.75}
                className="size-icon"
              />
              <span>{pin.pinned ? pin.unpinLabel : pin.pinLabel}</span>
            </DropdownMenuItem>
          )}
          {items
            ?.filter((item) => !item.destructive)
            .map((item) => (
              <DropdownMenuItem
                key={item.key}
                disabled={item.disabled}
                onSelect={(e) => {
                  e.stopPropagation();
                  item.onSelect();
                }}
              >
                {item.icon}
                <span>{item.label}</span>
              </DropdownMenuItem>
            ))}
          {hasSavedRunSettings && (
            <DropdownMenuItem
              onSelect={(e) => {
                e.stopPropagation();
                handleResetRunSettings();
              }}
            >
              <HugeiconsIcon
                icon={Undo02Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
              <span>{t("composerModelPicker.rowMenu.resetRunSettings")}</span>
            </DropdownMenuItem>
          )}
          {canReveal && (
            <DropdownMenuItem
              onSelect={(e) => {
                e.stopPropagation();
                handleReveal();
              }}
            >
              <HugeiconsIcon
                icon={Folder01Icon}
                strokeWidth={1.75}
                className="size-icon"
              />
              <span>{revealLabel}</span>
            </DropdownMenuItem>
          )}
          {update && (
            <DropdownMenuItem
              disabled={update.disabled}
              onSelect={(e) => {
                e.stopPropagation();
                setUpdateOpen(true);
              }}
            >
              <RefreshGlyph className="size-icon" />
              <span>{t("composerModelPicker.rowMenu.update")}</span>
            </DropdownMenuItem>
          )}
          {(del || destructiveItems.length > 0) &&
            (canReveal ||
              pin ||
              update ||
              items?.some((item) => !item.destructive) ||
              hasSavedRunSettings) && <DropdownMenuSeparator />}
          {del && (
            <>
              <DropdownMenuItem
                variant="destructive"
                disabled={del.disabled}
                onSelect={(e) => {
                  e.stopPropagation();
                  setDeleteOpen(true);
                }}
              >
                <HugeiconsIcon
                  icon={TrashIcon}
                  strokeWidth={1.75}
                  className="size-icon"
                />
                <span>{t(del.keepsFiles ? "common.remove" : "common.delete")}</span>
              </DropdownMenuItem>
            </>
          )}
          {destructiveItems.map((item) => (
            <DropdownMenuItem
              key={item.key}
              variant="destructive"
              disabled={item.disabled}
              onSelect={(e) => {
                e.stopPropagation();
                item.onSelect();
              }}
            >
              {item.icon}
              <span>{item.label}</span>
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>

      {del && asked.del && (
        <DeleteConfirmDialog
          open={deleteOpen}
          onOpenChange={(nextOpen) => {
            if (!nextOpen && deleting) return;
            setDeleteOpen(nextOpen);
          }}
          title={del.title}
          description={
            <>
              {del.description}
              <DeleteImpactSummary impact={deleteImpact} />
              <LocalDeletePlanSummary {...localPlan} />
              <ForeignFilesNote path={deleteOpen ? del.trainedPath : null} />
            </>
          }
          deleting={deleting}
          confirmLabel={del.keepsFiles ? t("common.remove") : undefined}
          {...deleteConfirmGate(deleteImpact)}
          {...(localPlan.blocked ? { blocked: true } : {})}
          onConfirm={() => void handleDeleteConfirm()}
        />
      )}

      {update && asked.update && (
        <UpdateConfirmDialog
          open={updateOpen}
          onOpenChange={setUpdateOpen}
          title={update.title}
          description={update.description}
          updating={false}
          onConfirm={handleUpdateConfirm}
        />
      )}
    </>
  );
}
