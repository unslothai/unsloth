// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { usePinnedModelsStore } from "@/features/model-picker";
import { retargetLocalRunSettings } from "@/features/model-picker/model-config/saved-run-settings";
import { toast } from "@/lib/toast";
import { useEffect, useMemo, useState } from "react";
import {
  type MoveLocalModelResult,
  getModelsFolder,
  moveLocalModel,
} from "../inventory/api";
import { useScanFolders } from "../inventory/scan-folders-store";

const UNUSABLE_FOLDER_STATUSES = new Set([
  "missing",
  "permission_denied",
  "unreadable",
]);

function normalizeComparePath(rawPath: string): string {
  const trimmed = rawPath.trim().replace(/[\\]+/g, "/");
  if (!trimmed) return "";
  if (trimmed === "/") return "/";
  const stripped = trimmed.replace(/\/+$/, "");
  if (/^[A-Za-z]:$/.test(stripped)) {
    return `${stripped}/`;
  }
  return stripped || "/";
}

function pathKey(normalizedPath: string): string {
  if (/^[A-Za-z]:\//.test(normalizedPath) || normalizedPath.startsWith("//")) {
    return normalizedPath.toLowerCase();
  }
  return normalizedPath;
}

function folderDisplayLabel(path: string, customLabel?: string): string {
  if (customLabel?.trim()) return customLabel.trim();
  const normalized = normalizeComparePath(path);
  const parts = normalized.split("/").filter(Boolean);
  return parts[parts.length - 1] ?? normalized;
}

function currentContainerDir(sourcePath: string): string {
  const normalized = normalizeComparePath(sourcePath);
  if (!normalized) return "";
  const parts = normalized.split("/");
  const hubRepoIndex = parts.findIndex((segment) =>
    segment.startsWith("models--"),
  );
  if (hubRepoIndex > 0) {
    return parts.slice(0, hubRepoIndex).join("/") || "/";
  }
  if (parts.length <= 1) return "";
  const parent = parts.slice(0, -1).join("/");
  if (/^[A-Za-z]:$/.test(parent)) {
    return `${parent}/`;
  }
  return parent || "/";
}

export interface MoveDestinationOption {
  path: string;
  label: string;
}

export function eligibleMoveDestinations(
  sourcePath: string,
  folders: ReadonlyArray<{ path: string; label?: string; status?: string }>,
): MoveDestinationOption[] {
  const excludedKey = pathKey(currentContainerDir(sourcePath));
  const seen = new Set<string>();
  const result: MoveDestinationOption[] = [];

  for (const folder of folders) {
    if (folder.status && UNUSABLE_FOLDER_STATUSES.has(folder.status)) {
      continue;
    }
    const normalized = normalizeComparePath(folder.path);
    if (!normalized) continue;
    const key = pathKey(normalized);
    if ((excludedKey && key === excludedKey) || seen.has(key)) {
      continue;
    }
    seen.add(key);
    result.push({
      path: folder.path.trim(),
      label: folderDisplayLabel(folder.path, folder.label),
    });
  }
  return result;
}

export function canMoveToHfCache(
  source?: string,
  sourcePath?: string,
): boolean {
  if (source) {
    return source === "hf_cache";
  }
  return Boolean(
    sourcePath && /(?:^|[\\/])models--[^\\/]+(?:[\\/]|$)/.test(sourcePath),
  );
}

export function buildMoveDestinationOptions(
  sourcePath: string,
  folders: ReadonlyArray<{ path: string; label?: string; status?: string }>,
  options?: { source?: string; hfCacheDir?: string | null },
): MoveDestinationOption[] {
  const candidates: Array<{ path: string; label?: string; status?: string }> =
    [];
  if (options?.hfCacheDir && canMoveToHfCache(options.source, sourcePath)) {
    candidates.push({
      path: options.hfCacheDir,
      label: "Hugging Face cache",
    });
  }
  for (const folder of folders) {
    candidates.push(folder);
  }
  return eligibleMoveDestinations(sourcePath, candidates);
}

export function MoveModelDialog({
  open,
  onOpenChange,
  modelLabel,
  sourcePath,
  source,
  modelId,
  onMoved,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  modelLabel: string;
  sourcePath: string;
  source?: string;
  modelId?: string;
  onMoved?: (result: MoveLocalModelResult) => void;
}) {
  const { folders, loading: foldersLoading } = useScanFolders(open);
  const [modelsFolder, setModelsFolder] = useState<string | null>(null);
  const [selectedDir, setSelectedDir] = useState("");
  const [leaveSymlink, setLeaveSymlink] = useState(false);
  const [moving, setMoving] = useState(false);
  const allowHfCache = canMoveToHfCache(source, sourcePath);

  useEffect(() => {
    if (!open || !allowHfCache) return;
    let cancelled = false;
    getModelsFolder()
      .then((path) => {
        if (!cancelled) setModelsFolder(path || null);
      })
      .catch(() => {
        if (!cancelled) setModelsFolder(null);
      });
    return () => {
      cancelled = true;
    };
  }, [allowHfCache, open]);

  const destinations = useMemo(
    () =>
      buildMoveDestinationOptions(sourcePath, folders, {
        source,
        hfCacheDir: allowHfCache ? modelsFolder : null,
      }),
    [allowHfCache, folders, modelsFolder, source, sourcePath],
  );

  const effectiveDestination = destinations.some((d) => d.path === selectedDir)
    ? selectedDir
    : (destinations[0]?.path ?? "");

  function handleOpenChange(nextOpen: boolean) {
    if (!nextOpen && moving) return;
    if (!nextOpen) {
      setSelectedDir("");
      setLeaveSymlink(false);
    }
    onOpenChange(nextOpen);
  }

  async function handleConfirm() {
    if (!effectiveDestination || moving) return;
    setMoving(true);
    try {
      const result = await moveLocalModel(sourcePath, effectiveDestination, {
        id: modelId,
        leaveSymlink,
      });
      toast.success(`Moved ${modelLabel}`, {
        description: result.destination_path || effectiveDestination,
      });
      usePinnedModelsStore
        .getState()
        .retargetLocalPins(result.source_path, result.destination_path);
      try {
        retargetLocalRunSettings(result.source_path, result.destination_path);
      } catch {
        toast.warning(
          "Model moved, but local run settings could not be updated.",
        );
      }
      onMoved?.(result);
      setSelectedDir("");
      setLeaveSymlink(false);
      onOpenChange(false);
    } catch (error) {
      toast.error(`Couldn't move ${modelLabel}`, {
        description: error instanceof Error ? error.message : String(error),
      });
    } finally {
      setMoving(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent
        className="max-w-[calc(480px*var(--ui-space-scale,1))]"
        onClick={(event) => event.stopPropagation()}
      >
        <DialogHeader>
          <DialogTitle>Move model to another folder</DialogTitle>
          <DialogDescription>
            Move{" "}
            <span className="font-medium text-foreground">{modelLabel}</span>{" "}
            from{" "}
            <span className="break-all font-mono text-xs">{sourcePath}</span>.
          </DialogDescription>
        </DialogHeader>

        {foldersLoading && destinations.length === 0 ? (
          <div className="flex items-center gap-2 py-4 text-ui-13 text-muted-foreground">
            <Spinner /> Loading registered folders…
          </div>
        ) : destinations.length === 0 ? (
          <p className="py-3 text-ui-13 text-muted-foreground">
            Add another custom model folder in Settings to move models between
            folders.
          </p>
        ) : (
          <div className="grid gap-4 py-1">
            <div className="grid gap-1.5">
              <label
                htmlFor="move-model-destination"
                className="text-ui-12 font-medium text-foreground"
              >
                Destination folder
              </label>
              <Select
                value={effectiveDestination}
                onValueChange={setSelectedDir}
                disabled={moving}
              >
                <SelectTrigger id="move-model-destination" className="w-full">
                  <SelectValue placeholder="Choose a destination folder" />
                </SelectTrigger>
                <SelectContent>
                  {destinations.map((dest) => (
                    <SelectItem key={dest.path} value={dest.path}>
                      <span className="flex min-w-0 items-center gap-2">
                        <span className="shrink-0 font-medium">
                          {dest.label}
                        </span>
                        <span className="truncate font-mono text-xs text-muted-foreground">
                          {dest.path}
                        </span>
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <label
              htmlFor="move-model-symlink"
              className="flex cursor-pointer items-center gap-2.5 text-ui-12p5 text-muted-foreground"
            >
              <Checkbox
                id="move-model-symlink"
                checked={leaveSymlink}
                disabled={moving}
                onCheckedChange={(checked) => setLeaveSymlink(checked === true)}
              />
              <span>Leave a symlink in the original folder</span>
            </label>
          </div>
        )}

        <DialogFooter>
          <Button
            type="button"
            variant="ghost"
            disabled={moving}
            onClick={() => handleOpenChange(false)}
          >
            Cancel
          </Button>
          <Button
            type="button"
            disabled={!effectiveDestination || moving}
            onClick={() => void handleConfirm()}
          >
            {moving ? (
              <>
                <Spinner /> Moving…
              </>
            ) : (
              "Move model"
            )}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
