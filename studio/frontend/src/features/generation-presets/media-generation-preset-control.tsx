// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { BookmarkIcon, TrashIcon } from "@/lib/hugeicons-derived";
import {
  ClipboardPasteIcon,
  UndoIcon,
  Upload01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Fragment, useState } from "react";
import { DEFAULT_PRESET_NAME } from "./preset-policy";
import type { MediaGenerationKind } from "./types";
import { Tick02Icon } from "@/lib/tick-icon";

interface MediaGenerationPresetControlProps {
  kind: MediaGenerationKind;
  presets: readonly { name: string }[];
  activePreset: string;
  ready: boolean;
  hasUnsavedChanges: boolean;
  onSelect: (name: string) => void;
  onSave: (name: string) => Promise<string | null>;
  onDelete: () => Promise<boolean>;
  onImportFromFile?: () => void;
  importLabel?: string;
  onPasteParameters?: () => void;
  /** A field across the settings panel instead of a chip. */
  wide?: boolean;
}

export function MediaGenerationPresetControl({
  kind,
  presets,
  activePreset,
  ready,
  hasUnsavedChanges,
  onSelect,
  onSave,
  onDelete,
  onImportFromFile,
  importLabel = "Load settings from an image",
  onPasteParameters,
  wide = false,
}: MediaGenerationPresetControlProps) {
  const [open, setOpen] = useState(false);
  const purpose = kind === "training" ? "image training" : `${kind} generation`;
  const [draftName, setDraftName] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const name = draftName ?? activePreset;
  const trimmed = name.trim();
  const matching = presets.find((preset) => preset.name === trimmed);
  const activeIsCustom =
    activePreset !== DEFAULT_PRESET_NAME &&
    presets.some((preset) => preset.name === activePreset);
  const canSave =
    ready &&
    !saving &&
    trimmed.length > 0 &&
    (trimmed !== activePreset ||
      hasUnsavedChanges ||
      !matching ||
      trimmed === DEFAULT_PRESET_NAME);
  let saveLabel = "Saved";
  if (trimmed === DEFAULT_PRESET_NAME) {
    saveLabel = "Save copy";
  } else if (!matching) {
    saveLabel = "Save";
  } else if (matching.name !== activePreset) {
    saveLabel = "Overwrite";
  } else if (hasUnsavedChanges) {
    saveLabel = "Update";
  }
  const changeOpen = (nextOpen: boolean) => {
    setOpen(nextOpen);
    if (!nextOpen) setDraftName(null);
  };

  const save = async () => {
    setSaving(true);
    try {
      const saved = await onSave(name);
      if (saved) {
        changeOpen(false);
      }
    } finally {
      setSaving(false);
    }
  };

  const remove = async () => {
    setSaving(true);
    try {
      if (await onDelete()) {
        changeOpen(false);
      }
    } finally {
      setSaving(false);
    }
  };

  return (
    <Popover open={open} onOpenChange={changeOpen}>
      <PopoverTrigger asChild={true}>
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={!ready || saving}
          aria-label={`Manage ${purpose} presets`}
          className={cn(
            "relative size-8 shrink-0 gap-1.5 rounded-full border-border/60 bg-background/70 p-0 text-xs font-medium shadow-none backdrop-blur-sm hover:bg-muted/70 sm:h-8 sm:w-auto sm:max-w-40 sm:px-2.5",
            open && "border-border bg-muted/70",
            wide &&
              "!h-9 w-full border-border !bg-background !px-3.5 text-ui-13 text-nav-fg hover:!bg-wash-5 dark:border-transparent dark:!bg-[var(--panel-input-surface)] dark:hover:!bg-[var(--panel-input-surface-hover)] justify-start backdrop-blur-none sm:w-full sm:max-w-none",
          )}
          data-testid={`${kind}-generation-presets`}
        >
          {!wide && (
            <HugeiconsIcon icon={BookmarkIcon} strokeWidth={1.75} className="size-3.5 shrink-0 text-muted-foreground" />
          )}
          <span className={cn("min-w-0 truncate", !wide && "hidden sm:block")}>
            {activePreset}
          </span>
          {hasUnsavedChanges ? (
            <span
              className={cn(
                "size-1.5 shrink-0 rounded-full bg-amber-500",
                !wide && "absolute right-1 top-1 ring-2 ring-background sm:static sm:ring-0",
              )}
              aria-label="Modified"
            />
          ) : null}
          <HugeiconsIcon
            icon={ChevronDownStandardIcon}
            className={cn(
              "size-3.5 shrink-0 text-muted-foreground transition-transform",
              wide ? "ml-auto" : "hidden sm:block",
              open && "rotate-180",
            )}
          />
        </Button>
      </PopoverTrigger>

      <PopoverContent
        align="end"
        sideOffset={8}
        collisionPadding={12}
        className={cn(
          "max-h-[var(--radix-popover-content-available-height)] w-[min(320px,calc(100vw-24px))] gap-0 overflow-hidden rounded-xl border-border/70 p-0 shadow-xl",
          wide && "w-(--radix-popover-trigger-width) rounded-3xl",
        )}
      >
        <div className="shrink-0 border-b border-border/60 px-4 py-3.5">
          <div className="flex items-center justify-between gap-3">
            <p className="font-heading text-sm font-medium">
              {kind === "training" ? "Training presets" : "Generation presets"}
            </p>
            {hasUnsavedChanges ? (
              <span className="rounded-full bg-amber-500/10 px-2 py-0.5 text-ui-10 font-medium text-amber-700 dark:text-amber-300">
                Modified
              </span>
            ) : null}
          </div>
        </div>

        <div className="max-h-48 min-h-0 overflow-y-auto overscroll-contain p-2">
          {presets.map((preset, index) => {
            const isActive = preset.name === activePreset;

            return (
              <Fragment key={preset.name}>
                {index === 1 ? (
                  <div className="mx-2 my-1 h-px bg-border/60" />
                ) : null}
                <button
                  type="button"
                  disabled={saving}
                  onClick={() => {
                    onSelect(preset.name);
                    changeOpen(false);
                  }}
                  className={cn(
                    "flex h-9 w-full items-center gap-2 rounded-md px-2.5 text-left text-xs transition-colors hover:bg-muted/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50",
                    isActive && "bg-muted font-medium",
                  )}
                >
                  <span className="min-w-0 flex-1 truncate">{preset.name}</span>
                  {preset.name === DEFAULT_PRESET_NAME ? (
                    <span className="text-ui-10 font-normal text-muted-foreground">
                      Built-in
                    </span>
                  ) : null}
                  {isActive ? (
                    <HugeiconsIcon icon={Tick02Icon} className="size-3.5 shrink-0 text-primary" />
                  ) : null}
                </button>
              </Fragment>
            );
          })}
        </div>

        {/* px-2 as the preset list, so the name field and Save meet the rows' hover edges. */}
        <div className="shrink-0 border-t border-border/60 bg-muted/20 px-2 py-3">
          <label
            htmlFor={`${kind}-generation-preset-name`}
            className="mb-2 block px-1 text-xs font-medium"
          >
            Save current settings
          </label>
          <div className="flex gap-2">
            <Input
              id={`${kind}-generation-preset-name`}
              value={name}
              disabled={saving}
              onChange={(event) => setDraftName(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && canSave) {
                  event.preventDefault();
                  save().catch(() => undefined);
                }
              }}
              placeholder="Preset name"
              maxLength={80}
              autoComplete="off"
              className="h-9 min-w-0 rounded-full bg-background"
            />
            <Button
              type="button"
              size="sm"
              disabled={!canSave}
              onClick={() => save().catch(() => undefined)}
              className="h-9 shrink-0 rounded-full px-3"
            >
              {saveLabel}
            </Button>
          </div>
          {hasUnsavedChanges || activePreset !== DEFAULT_PRESET_NAME ? (
            <button
              type="button"
              disabled={saving}
              onClick={() => {
                onSelect(DEFAULT_PRESET_NAME);
                changeOpen(false);
              }}
              className="mt-3 flex h-8 w-full items-center justify-center gap-1.5 rounded-full text-xs text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            >
              <HugeiconsIcon icon={UndoIcon} strokeWidth={1.75} className="size-3.5" />
              Reset to recommended
            </button>
          ) : null}
          {onImportFromFile ? (
            <button
              type="button"
              disabled={saving}
              onClick={() => {
                changeOpen(false);
                onImportFromFile();
              }}
              className="mt-3 flex h-8 w-full items-center justify-center gap-1.5 rounded-full text-xs text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            >
              <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} className="size-3.5" />
              {importLabel}
            </button>
          ) : null}
          {onPasteParameters ? (
            <button
              type="button"
              disabled={saving}
              onClick={() => {
                changeOpen(false);
                onPasteParameters();
              }}
              className="mt-1 flex h-8 w-full items-center justify-center gap-1.5 rounded-full text-xs text-muted-foreground transition-colors hover:bg-muted/70 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            >
              <HugeiconsIcon icon={ClipboardPasteIcon} strokeWidth={1.75} className="size-3.5" />
              Paste generation parameters
            </button>
          ) : null}
          {activeIsCustom ? (
            <button
              type="button"
              disabled={saving}
              onClick={() => remove().catch(() => undefined)}
              className="mt-3 flex h-8 w-full items-center justify-center gap-1.5 rounded-full text-xs text-muted-foreground transition-colors hover:bg-destructive/10 hover:text-destructive focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring/50"
            >
              <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} className="size-3.5" />
              Delete preset
            </button>
          ) : null}
        </div>
      </PopoverContent>
    </Popover>
  );
}
