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
import {
  bumpInventoryVersion,
  getInventoryVersion,
  useInventoryVersion,
} from "@/features/hub/stores/inventory-events";
import { type TranslationKey, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  type CacheBreakdownEntry,
  type CacheEntry,
  type CacheInventory,
  type CacheKey,
  type CacheReadOptions,
  bulkPurgeKeys,
  loadCacheBreakdown,
  loadCacheInventory,
  purgeCaches,
} from "../api/caches";
import { SettingsCardRow } from "./storage-overview";
import { HfCacheModelClear } from "./hf-cache-model-clear";
import { NpuModelClear, refreshNpuCatalogIfListed } from "./npu-model-clear";

export function formatCacheSize(bytes: number): string {
  const safe = Number.isFinite(bytes) && bytes > 0 ? bytes : 0;
  if (safe >= 1e9) {
    const gb = safe / 1e9;
    return `${gb >= 10 ? gb.toFixed(1) : gb.toFixed(2)} GB`;
  }
  if (safe >= 1e6) return `${Math.round(safe / 1e6)} MB`;
  if (safe >= 1e3) return `${Math.round(safe / 1e3)} KB`;
  return `${Math.round(safe)} B`;
}

const CACHE_NAME_KEYS: Record<CacheKey, TranslationKey> = {
  uv: "settings.resources.storage.caches.names.uv",
  pip: "settings.resources.storage.caches.names.pip",
  npm: "settings.resources.storage.caches.names.npm",
  bun: "settings.resources.storage.caches.names.bun",
  // biome-ignore lint/style/useNamingConvention: API schema
  torch_inductor: "settings.resources.storage.caches.names.torchInductor",
  // biome-ignore lint/style/useNamingConvention: API schema
  torch_extensions: "settings.resources.storage.caches.names.torchExtensions",
  triton: "settings.resources.storage.caches.names.triton",
  cuda: "settings.resources.storage.caches.names.cuda",
  numba: "settings.resources.storage.caches.names.numba",
  matplotlib: "settings.resources.storage.caches.names.matplotlib",
  vllm: "settings.resources.storage.caches.names.vllm",
  // biome-ignore lint/style/useNamingConvention: API schema
  unsloth_compiled: "settings.resources.storage.caches.names.unslothCompiled",
  // biome-ignore lint/style/useNamingConvention: API schema
  mlx_diffusion: "settings.resources.storage.caches.names.mlxDiffusion",
  // biome-ignore lint/style/useNamingConvention: API schema
  unsloth_fp8: "settings.resources.storage.caches.names.unslothFp8",
  // biome-ignore lint/style/useNamingConvention: API schema
  hf_xet: "settings.resources.storage.caches.names.hfXet",
  // biome-ignore lint/style/useNamingConvention: API schema
  hf_assets: "settings.resources.storage.caches.names.hfAssets",
  // biome-ignore lint/style/useNamingConvention: API schema
  hf_datasets: "settings.resources.storage.caches.names.hfDatasets",
  // biome-ignore lint/style/useNamingConvention: API schema
  hf_hub: "settings.resources.storage.caches.names.hfHub",
  // biome-ignore lint/style/useNamingConvention: API schema
  npu_models: "settings.resources.storage.caches.names.npuModels",
};

const OPT_IN_COST_KEYS: Partial<Record<CacheKey, TranslationKey>> = {
  // biome-ignore lint/style/useNamingConvention: API schema
  hf_hub: "settings.resources.storage.caches.hubCost",
  // biome-ignore lint/style/useNamingConvention: API schema
  hf_datasets: "settings.resources.storage.caches.datasetsCost",
  // biome-ignore lint/style/useNamingConvention: API schema
  npu_models: "settings.resources.storage.caches.npuCost",
};

const HUB_INVENTORY_KEYS: ReadonlySet<CacheKey> = new Set<CacheKey>([
  "hf_hub",
  "hf_datasets",
]);

type PurgeTarget = { kind: "bulk" } | { kind: "single"; key: CacheKey };

/** Model caches can't promise downloaded models are untouched. */
export function singleClearDescriptionKeys(key: CacheKey): TranslationKey[] {
  const cost = OPT_IN_COST_KEYS[key];
  const spared: TranslationKey[] =
    key === "hf_hub" || key === "npu_models"
      ? []
      : ["settings.resources.storage.caches.safety"];
  return cost ? [cost, ...spared] : spared;
}

export function presentCaches(inventory: CacheInventory | null): CacheEntry[] {
  if (!inventory) return [];
  return inventory.caches
    .filter((entry) => entry.present)
    .sort(
      (first, second) =>
        second.sizeBytes - first.sizeBytes ||
        first.key.localeCompare(second.key),
    );
}

/** Emptied rows stay, or a double click on Clear hits the next cache. */
export function keepRowOrder(
  order: readonly CacheKey[],
  entries: readonly CacheEntry[],
): readonly CacheKey[] {
  const added = entries.filter((entry) => !order.includes(entry.key));
  return added.length > 0
    ? [...order, ...added.map((entry) => entry.key)]
    : order;
}

// A slow cache may answer from its last walk: re-ask.
const FOLLOW_UP_MS = 2000;
const FOLLOW_UP_LIMIT = 60;

export function useCacheStorage() {
  const t = useT();
  const [inventory, setInventory] = useState<CacheInventory | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [clearing, setClearing] = useState(false);
  const [measured, setMeasured] = useState(0);

  const latestRequest = useRef(0);
  const followUp = useRef<ReturnType<typeof setTimeout> | null>(null);
  const rechecking = useRef(false);

  const cancelFollowUp = useCallback(() => {
    if (followUp.current !== null) clearTimeout(followUp.current);
    followUp.current = null;
  }, []);

  const scheduleFollowUp = useCallback(
    (wanted: boolean, request: number, run: () => void) => {
      if (!wanted) return;
      followUp.current = setTimeout(() => {
        followUp.current = null;
        if (request === latestRequest.current) run();
      }, FOLLOW_UP_MS);
    },
    [],
  );

  const refresh = useCallback(
    async (options: CacheReadOptions = {}, firstAttempt = 0) => {
      cancelFollowUp();
      const load = async (attempt: number) => {
        const request = ++latestRequest.current;
        const full =
          attempt === 0 && options.refresh === true && !options.group;
        if (full) rechecking.current = true;
        if (attempt === 0) setLoading(true);
        try {
          const next = await loadCacheInventory(attempt === 0 ? options : {});
          if (request !== latestRequest.current) return;
          setInventory(next);
          setLoadError(null);
          if (attempt === 0) setMeasured((count) => count + 1);
          scheduleFollowUp(
            next.refreshing && attempt < FOLLOW_UP_LIMIT,
            request,
            () => void load(attempt + 1),
          );
        } catch (error) {
          if (request !== latestRequest.current || attempt > 0) return;
          setLoadError(
            error instanceof Error
              ? error.message
              : t("settings.resources.storage.caches.measureFailed"),
          );
        } finally {
          if (full) rechecking.current = false;
          if (attempt === 0 && request === latestRequest.current) {
            setLoading(false);
          }
        }
      };
      await load(firstAttempt);
    },
    [t, cancelFollowUp, scheduleFollowUp],
  );

  const inventoryVersion = useInventoryVersion();
  const measuredVersion = useRef(inventoryVersion);

  useEffect(() => {
    const moved = measuredVersion.current !== inventoryVersion;
    measuredVersion.current = inventoryVersion;
    // A replaced full Recheck must stay full.
    const changed: CacheReadOptions = rechecking.current
      ? { refresh: true }
      : { refresh: true, group: "models" };
    void refresh(moved ? changed : {});
    return () => {
      latestRequest.current += 1;
      if (followUp.current !== null) clearTimeout(followUp.current);
      followUp.current = null;
    };
  }, [refresh, inventoryVersion]);

  const entries = presentCaches(inventory);
  const bulkKeys = inventory ? bulkPurgeKeys(inventory) : [];
  const reclaimable = inventory?.reclaimableBytes ?? 0;

  const runPurge = async (keys: readonly CacheKey[]): Promise<boolean> => {
    setClearing(true);
    cancelFollowUp();
    const request = ++latestRequest.current;
    try {
      const outcome = await purgeCaches(keys);
      setMeasured((count) => count + 1);
      if (request === latestRequest.current) {
        setInventory(outcome.inventory);
        scheduleFollowUp(
          outcome.inventory.refreshing,
          request,
          () => void refresh({}, 1),
        );
      }
      if (keys.some((key) => HUB_INVENTORY_KEYS.has(key))) {
        // Marking our own bump avoids a cold re-walk.
        bumpInventoryVersion();
        measuredVersion.current = getInventoryVersion();
      }
      if (keys.includes("npu_models")) refreshNpuCatalogIfListed();
      const failures = outcome.results.flatMap((result) => result.errors);
      if (failures.length > 0) {
        toast.warning(t("settings.resources.storage.caches.partial"), {
          description: failures[0],
        });
        return true;
      }
      toast.success(
        t("settings.resources.storage.caches.cleared", {
          size: formatCacheSize(outcome.freedBytes),
        }),
      );
      return true;
    } catch (error) {
      toast.error(t("settings.resources.storage.caches.clearFailed"), {
        description: error instanceof Error ? error.message : undefined,
      });
      return false;
    } finally {
      setClearing(false);
      if (request === latestRequest.current) setLoading(false);
    }
  };

  return {
    inventory,
    loading,
    loadError,
    clearing,
    measured,
    entries,
    bulkKeys,
    reclaimable,
    refresh,
    runPurge,
  };
}

export type CacheStorage = ReturnType<typeof useCacheStorage>;

const HF_REPO_PREFIX = /^(models|datasets|spaces)--/;

export function HuggingFaceCacheFolders({
  entry,
  version,
  disabled = false,
}: { entry: CacheEntry; version: CacheInventory | null; disabled?: boolean }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [rows, setRows] = useState<CacheBreakdownEntry[] | null>(null);
  const [rowsVersion, setRowsVersion] = useState(version);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!open) {
      return;
    }
    let current = true;
    void loadCacheBreakdown(entry.key).then(
      (next) => {
        if (current) {
          setError(null);
          setRowsVersion(version);
          setRows(
            next.filter((row) => row.sizeBytes > 0 || row.deleteAllowed),
          );
        }
      },
      (reason) => {
        if (current) {
          setError(reason instanceof Error ? reason.message : String(reason));
        }
      },
    );
    return () => {
      current = false;
    };
  }, [open, entry.key, version]);
  const toggle = () => {
    setRows(null);
    setError(null);
    setOpen((value) => !value);
  };
  const outdated = disabled || rowsVersion !== version;
  return (
    <div className="mt-1 min-w-0">
      <Button
        variant="ghost"
        size="xs"
        aria-expanded={open}
        onClick={toggle}
      >
        {t(
          open
            ? "settings.resources.storage.caches.hideFolders"
            : "settings.resources.storage.caches.showFolders",
        )}
      </Button>
      {open ? (
        <div
          className="mt-1 flex flex-col gap-1 text-xs text-muted-foreground"
          aria-live="polite"
        >
          {error ? (
            <span role="alert">{error}</span>
          ) : rows === null ? (
            t("settings.resources.storage.caches.measuring")
          ) : rows.length === 0 ? (
            t("settings.resources.storage.caches.empty")
          ) : (
            rows.map((row) => (
              <div
                key={row.path}
                title={row.path}
                className="flex min-w-0 justify-between gap-4"
              >
                <span className="truncate font-mono">
                  {entry.key === "npu_models"
                    ? row.name
                    : (row.repoId ??
                      row.name
                        .replace(HF_REPO_PREFIX, "")
                        .replaceAll("--", "/"))}
                </span>
                <div className="flex shrink-0 items-center gap-2">
                  <span className="tabular-nums">
                    {formatCacheSize(row.sizeBytes)}
                  </span>
                  <span className="w-12">
                    {row.deleteAllowed &&
                    row.repoType === "model" &&
                    row.repoId &&
                    row.cachePath ? (
                      <HfCacheModelClear
                        repoId={row.repoId}
                        cachePath={row.cachePath}
                        disabled={outdated}
                      />
                    ) : entry.key === "npu_models" &&
                      row.deleteAllowed &&
                      row.checkpoint ? (
                      <NpuModelClear
                        name={row.name}
                        checkpoint={row.checkpoint}
                        path={row.path}
                        disabled={outdated}
                      />
                    ) : null}
                  </span>
                </div>
              </div>
            ))
          )}
        </div>
      ) : null}
    </div>
  );
}

export function CacheStorageRows({ cache }: { cache: CacheStorage }) {
  const t = useT();
  const {
    inventory,
    loading,
    loadError,
    clearing,
    entries,
    bulkKeys,
    reclaimable,
  } = cache;
  const [expanded, setExpanded] = useState(false);
  const [target, setTarget] = useState<PurgeTarget | null>(null);
  const [order, setOrder] = useState<readonly CacheKey[]>([]);
  const nextOrder = expanded ? keepRowOrder(order, entries) : order;
  if (nextOrder !== order) setOrder(nextOrder);
  const rows = nextOrder.flatMap(
    (key) => inventory?.caches.find((entry) => entry.key === key) ?? [],
  );
  const runPurge = async (keys: readonly CacheKey[]) => {
    if (await cache.runPurge(keys)) setTarget(null);
  };

  const confirmTitle =
    target?.kind === "single"
      ? t("settings.resources.storage.caches.confirmOneTitle", {
          name: t(CACHE_NAME_KEYS[target.key]),
        })
      : t("settings.resources.storage.caches.confirmTitle");
  const confirmDescription =
    target?.kind === "single"
      ? singleClearDescriptionKeys(target.key)
          .map((key) => t(key))
          .join(" ")
      : `${t("settings.resources.storage.caches.confirmDescription", {
          size: formatCacheSize(reclaimable),
        })} ${t("settings.resources.storage.caches.safety")}`;

  return (
    <>
      <SettingsCardRow
        label={t("settings.resources.storage.caches.label")}
        description={
          loadError
            ? loadError
            : loading && !inventory
              ? t("settings.resources.storage.caches.measuring")
              : t("settings.resources.storage.caches.description", {
                  size: formatCacheSize(inventory?.totalBytes ?? 0),
                  reclaimable: formatCacheSize(reclaimable),
                })
        }
        hint={t("settings.resources.storage.caches.hint")}
      >
        <Button
          variant="outline"
          size="sm"
          disabled={loading || clearing}
          onClick={() => {
            setOrder([]);
            setExpanded((open) => !open);
          }}
        >
          {expanded
            ? t("settings.resources.storage.caches.hideDetailsAction")
            : t("settings.resources.storage.caches.detailsAction")}
        </Button>
        <Button
          variant="destructive"
          size="sm"
          disabled={
            loading || clearing || loadError !== null || bulkKeys.length === 0
          }
          onClick={() => setTarget({ kind: "bulk" })}
        >
          <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
          {t("settings.resources.storage.caches.clearAction")}
        </Button>
      </SettingsCardRow>

      {expanded ? (
        <div className="flex flex-col pb-2">
          {rows.length === 0 ? (
            <p className="py-2 text-xs text-muted-foreground">
              {t("settings.resources.storage.caches.empty")}
            </p>
          ) : (
            rows.map((entry) => (
              <div
                key={entry.key}
                className="flex flex-wrap items-start justify-between gap-2 border-t border-border/60 py-2.5"
              >
                <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                  <span className="text-sm text-foreground">
                    {t(CACHE_NAME_KEYS[entry.key])}
                  </span>
                  <span
                    title={(entry.measuredPaths ?? entry.paths).join("\n")}
                    className="max-w-lg truncate font-mono text-ui-11 text-muted-foreground"
                  >
                    {(entry.measuredPaths ?? entry.paths)[0] ?? ""}
                  </span>
                  {entry.optIn && OPT_IN_COST_KEYS[entry.key] ? (
                    <span className="text-xs text-amber-600 dark:text-amber-400">
                      {t(OPT_IN_COST_KEYS[entry.key] as TranslationKey)}
                    </span>
                  ) : null}
                  {entry.key === "hf_hub" &&
                  entry.purgeable &&
                  (entry.clearEntryCount ?? 0) > 0 &&
                  entry.clearSizeBytes != null &&
                  entry.clearSizeBytes !== entry.sizeBytes ? (
                    <span className="text-xs text-muted-foreground">
                      {t("settings.resources.storage.caches.confirmDescription", {
                        size: formatCacheSize(entry.clearSizeBytes),
                      })}
                    </span>
                  ) : null}
                  {entry.blockedReason ? (
                    <span className="text-xs text-muted-foreground">
                      {t("settings.resources.storage.caches.blocked", {
                        reason: entry.blockedReason,
                      })}
                    </span>
                  ) : null}
                  {entry.measuredPaths?.some(
                    (path) => !entry.paths.includes(path),
                  ) ? (
                    <span className="text-xs text-muted-foreground">
                      {t("settings.resources.storage.caches.previousLocations")}
                    </span>
                  ) : null}
                </div>
                <div data-title-line-control={true} className="flex shrink-0 gap-3">
                  <span className="text-xs tabular-nums text-muted-foreground">
                    {formatCacheSize(entry.sizeBytes)}
                  </span>
                  <Button
                    variant="ghost"
                    size="xs"
                    disabled={
                      loading ||
                      clearing ||
                      loadError !== null ||
                      !entry.purgeable ||
                      (entry.clearEntryCount ?? entry.entryCount) === 0
                    }
                    onClick={() =>
                      entry.optIn
                        ? setTarget({ kind: "single", key: entry.key })
                        : void runPurge([entry.key])
                    }
                  >
                    {t("settings.resources.storage.caches.clearOneAction")}
                  </Button>
                </div>
                {entry.key === "hf_hub" ||
                entry.key === "hf_datasets" ||
                entry.key === "npu_models" ? (
                  <div className="min-w-0 basis-full">
                    <HuggingFaceCacheFolders
                      entry={entry}
                      version={inventory}
                      disabled={loading || clearing}
                    />
                  </div>
                ) : null}
              </div>
            ))
          )}
        </div>
      ) : null}

      <Dialog
        open={target !== null}
        onOpenChange={(open) => {
          if (!open) setTarget(null);
        }}
      >
        <DialogContent className="max-w-md">
          <DialogHeader>
            <DialogTitle>{confirmTitle}</DialogTitle>
            <DialogDescription>{confirmDescription}</DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setTarget(null)}>
              {t("common.cancel")}
            </Button>
            <Button
              variant="destructive"
              disabled={loading || clearing || loadError !== null}
              onClick={() =>
                void runPurge(
                  target?.kind === "single" ? [target.key] : bulkKeys,
                )
              }
            >
              {clearing
                ? t("settings.resources.storage.caches.clearingAction")
                : t("settings.resources.storage.caches.clearAction")}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  );
}
