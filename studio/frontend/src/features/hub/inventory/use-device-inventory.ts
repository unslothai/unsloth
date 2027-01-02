// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  type CachedDatasetRepo,
  type CachedGgufRepo,
  type CachedModelRepo,
  type LocalDatasetInfo,
  type LocalModelInfo,
  fetchCachedGgufInventory,
  fetchCachedModelsInventory,
  listCachedDatasets,
  listLocalDatasets,
  listLocalModels,
  listUnslothModels,
} from "./api";
import { useDebouncedValue } from "@/hooks/use-debounced-value";
import { ensureHiddenModelMatchers } from "../lib/hidden-models";
import { fingerprintToken } from "../lib/token-fingerprint";
import { useInventoryVersion } from "../stores/inventory-events";
import { useCallback, useEffect, useMemo } from "react";
import { create } from "zustand";
import { useShallow } from "zustand/react/shallow";
import {
  inventoryRefreshDecision,
  nextRevalidationStamp,
} from "./inventory-freshness";
import { shareRows } from "./share-rows";

export type DeviceInventorySource =
  | "cachedGguf"
  | "cachedModels"
  | "cachedDatasets"
  | "localModels"
  | "unslothModels"
  | "localDatasets";

export type DeviceInventoryRows = {
  cachedGguf: CachedGgufRepo[];
  cachedModels: CachedModelRepo[];
  cachedDatasets: CachedDatasetRepo[];
  localModels: LocalModelInfo[];
  unslothModels: LocalModelInfo[];
  localDatasets: LocalDatasetInfo[];
};

export type DeviceInventorySourceState<Rows extends readonly unknown[]> = {
  rows: Rows;
  loading: boolean;
  ready: boolean;
  error: string | null;
  key: string | null;
  refreshedAt: number | null;
  refreshStartedAt: number | null;
  revalidatedAt: number | null;
};

type DeviceInventoryState = {
  [K in DeviceInventorySource]: DeviceInventorySourceState<
    DeviceInventoryRows[K]
  >;
};

type FetchInventorySourceOptions = {
  hfToken?: string | null;
  tokenFingerprint?: string;
  inventoryVersion: number;
  force?: boolean;
};

type UseDeviceInventoryOptions = {
  hfToken?: string | null;
  enabled?: boolean;
};

type UseDeviceInventoryResult<
  Sources extends readonly DeviceInventorySource[],
> = Pick<DeviceInventoryState, Sources[number]> & {
  upToDate: boolean;
  refresh: () => Promise<void>;
  refreshIfOlderThan: (maxAgeMs: number) => Promise<void>;
};

type InventorySourceFetchResult<K extends DeviceInventorySource> = {
  rows: DeviceInventoryRows[K];
  scanConfirmed: boolean;
};

const TOKEN_SCOPED_SOURCES = new Set<DeviceInventorySource>([
  "cachedGguf",
  "cachedModels",
]);
const TOKEN_SCOPED_INVENTORY_DEBOUNCE_MS = 500;

const inFlight = new Map<string, Promise<unknown>>();
const forceQueue = new Map<string, Promise<unknown>>();

function emptySource<
  Rows extends readonly unknown[],
>(): DeviceInventorySourceState<Rows> {
  return {
    rows: [] as unknown as Rows,
    loading: false,
    ready: false,
    error: null,
    key: null,
    refreshedAt: null,
    refreshStartedAt: null,
    revalidatedAt: null,
  };
}

export const useDeviceInventoryStore = create<DeviceInventoryState>(() => ({
  cachedGguf: emptySource<CachedGgufRepo[]>(),
  cachedModels: emptySource<CachedModelRepo[]>(),
  cachedDatasets: emptySource<CachedDatasetRepo[]>(),
  localModels: emptySource<LocalModelInfo[]>(),
  unslothModels: emptySource<LocalModelInfo[]>(),
  localDatasets: emptySource<LocalDatasetInfo[]>(),
}));

function sourceRequestKey(
  source: DeviceInventorySource,
  inventoryVersion: number,
  tokenFingerprint: string,
): string {
  const tokenPart = TOKEN_SCOPED_SOURCES.has(source)
    ? tokenFingerprint
    : "local";
  return `${source}:${inventoryVersion}:${tokenPart}`;
}

function fetchErrorMessage(
  source: DeviceInventorySource,
  error: unknown,
): string {
  if (error instanceof Error && error.message.trim()) {
    return error.message;
  }
  switch (source) {
    case "cachedGguf":
      return "Couldn't scan cached GGUF models";
    case "cachedModels":
      return "Couldn't scan cached Hugging Face models";
    case "cachedDatasets":
      return "Couldn't scan cached datasets";
    case "localModels":
      return "Couldn't scan local models";
    case "unslothModels":
      return "Couldn't scan trained and exported models";
    case "localDatasets":
      return "Couldn't scan local datasets";
    default:
      return "Couldn't scan inventory";
  }
}

function logInventorySourceFailure(
  source: DeviceInventorySource,
  error: unknown,
): void {
  if (!import.meta.env?.DEV) {
    return;
  }
  console.warn(`Inventory source "${source}" failed to refresh:`, error);
}

/** Model rows land only once the hidden-model matchers have, as readers filter with them. */
async function runSourceFetch<K extends DeviceInventorySource>(
  source: K,
  hfToken?: string | null,
): Promise<InventorySourceFetchResult<K>> {
  switch (source) {
    case "cachedGguf": {
      const [result] = await Promise.all([
        fetchCachedGgufInventory(hfToken),
        ensureHiddenModelMatchers(),
      ]);
      return {
        rows: result.cached as DeviceInventoryRows[K],
        scanConfirmed: result.scan_confirmed !== false,
      };
    }
    case "cachedModels": {
      const [result] = await Promise.all([
        fetchCachedModelsInventory(hfToken),
        ensureHiddenModelMatchers(),
      ]);
      return {
        rows: result.cached as DeviceInventoryRows[K],
        scanConfirmed: result.scan_confirmed !== false,
      };
    }
    case "cachedDatasets":
      return {
        rows: (await listCachedDatasets()) as DeviceInventoryRows[K],
        scanConfirmed: true,
      };
    case "localModels": {
      const [result] = await Promise.all([
        listLocalModels(),
        ensureHiddenModelMatchers(),
      ]);
      return {
        rows: result.models as DeviceInventoryRows[K],
        scanConfirmed: true,
      };
    }
    case "unslothModels":
      return {
        rows: (await listUnslothModels()).models as DeviceInventoryRows[K],
        scanConfirmed: true,
      };
    case "localDatasets":
      return {
        rows: (await listLocalDatasets()).datasets as DeviceInventoryRows[K],
        scanConfirmed: true,
      };
    default:
      throw new Error("Unsupported inventory source");
  }
}

function updateSourceState<K extends DeviceInventorySource>(
  source: K,
  patch: Partial<DeviceInventorySourceState<DeviceInventoryRows[K]>>,
): void {
  useDeviceInventoryStore.setState((state) => ({
    [source]: {
      ...state[source],
      ...patch,
    },
  }));
}

export function fetchInventorySource<K extends DeviceInventorySource>(
  source: K,
  options: FetchInventorySourceOptions,
): Promise<DeviceInventoryRows[K]> {
  const tokenFingerprint =
    options.tokenFingerprint ?? fingerprintToken(options.hfToken);
  const key = sourceRequestKey(
    source,
    options.inventoryVersion,
    tokenFingerprint,
  );
  const current = useDeviceInventoryStore.getState()[
    source
  ] as DeviceInventorySourceState<DeviceInventoryRows[K]>;
  const pending = inFlight.get(key) as
    | Promise<DeviceInventoryRows[K]>
    | undefined;
  if (pending) {
    if (!options.force) {
      return pending;
    }
    const queued = forceQueue.get(key) as
      | Promise<DeviceInventoryRows[K]>
      | undefined;
    if (queued) {
      return queued;
    }
    const refetch = pending
      .catch(() => undefined)
      .then(() => fetchInventorySource(source, options))
      .finally(() => {
        if (forceQueue.get(key) === refetch) {
          forceQueue.delete(key);
        }
      });
    forceQueue.set(key, refetch);
    return refetch;
  }
  if (
    !options.force &&
    current.ready &&
    current.error === null &&
    current.key === key
  ) {
    return Promise.resolve(current.rows);
  }

  // Carry `ready` across refetches so known state does not flash a spinner.
  updateSourceState(source, {
    loading: true,
    ready: current.ready,
    error: null,
    key,
    refreshedAt: current.key === key ? current.refreshedAt : null,
    refreshStartedAt: current.key === key ? current.refreshStartedAt : null,
    revalidatedAt: current.key === key ? current.revalidatedAt : null,
  });

  const refreshStartedAt = Date.now();
  const request = runSourceFetch(source, options.hfToken)
    .then(({ rows: fetched, scanConfirmed }) => {
      let rows = fetched;
      if (useDeviceInventoryStore.getState()[source].key === key) {
        const refreshedAt = Date.now();
        const stored = useDeviceInventoryStore.getState()[source]
          .rows as DeviceInventoryRows[K];
        rows = shareRows(stored, fetched);
        updateSourceState(source, {
          rows,
          loading: false,
          ready: true,
          error: null,
          key,
          refreshedAt,
          refreshStartedAt: scanConfirmed ? refreshStartedAt : null,
          revalidatedAt: nextRevalidationStamp({
            force: Boolean(options.force),
            requestKey: key,
            previous: {
              key: current.key,
              ready: current.ready,
              error: current.error,
              rowCount: current.rows.length,
              revalidatedAt: current.revalidatedAt,
            },
            rowCount: rows.length,
            now: refreshedAt,
          }),
        });
      }
      return rows;
    })
    .catch((error) => {
      if (useDeviceInventoryStore.getState()[source].key === key) {
        updateSourceState(source, {
          loading: false,
          ready: current.ready,
          error: fetchErrorMessage(source, error),
          key,
        });
      }
      throw error;
    })
    .finally(() => {
      if (inFlight.get(key) === request) {
        inFlight.delete(key);
      }
    });

  inFlight.set(key, request);
  return request;
}

export function useTokenScopedInventoryRequestOptions(
  inventoryVersion: number,
  hfToken?: string | null,
) {
  const debouncedInventoryVersion = useDebouncedValue(
    inventoryVersion,
    TOKEN_SCOPED_INVENTORY_DEBOUNCE_MS,
  );
  const debouncedHfToken = useDebouncedValue(
    hfToken ?? undefined,
    TOKEN_SCOPED_INVENTORY_DEBOUNCE_MS,
  );
  const tokenFingerprint = useMemo(
    () => fingerprintToken(debouncedHfToken),
    [debouncedHfToken],
  );
  return useMemo(
    () => ({
      hfToken: debouncedHfToken,
      inventoryVersion: debouncedInventoryVersion,
      tokenFingerprint,
    }),
    [debouncedHfToken, debouncedInventoryVersion, tokenFingerprint],
  );
}

export function useDeviceInventorySources<
  const Sources extends readonly DeviceInventorySource[],
>(
  sources: Sources,
  options: UseDeviceInventoryOptions = {},
): UseDeviceInventoryResult<Sources> {
  const rawInventoryVersion = useInventoryVersion();
  const rawHfToken = options.hfToken ?? undefined;
  const tokenScopedOptions = useTokenScopedInventoryRequestOptions(
    rawInventoryVersion,
    rawHfToken,
  );
  const enabled = options.enabled ?? true;
  const sourceKey = sources.join("|");
  const sourceList = useMemo(
    () => sourceKey.split("|").filter(Boolean) as DeviceInventorySource[],
    [sourceKey],
  );
  const hasTokenScopedSources = useMemo(
    () => sourceList.some((source) => TOKEN_SCOPED_SOURCES.has(source)),
    [sourceList],
  );
  const inventoryVersion = hasTokenScopedSources
    ? tokenScopedOptions.inventoryVersion
    : rawInventoryVersion;
  const hfToken = hasTokenScopedSources
    ? tokenScopedOptions.hfToken
    : rawHfToken;
  const tokenFingerprint = hasTokenScopedSources
    ? tokenScopedOptions.tokenFingerprint
    : fingerprintToken(rawHfToken);
  const state = useDeviceInventoryStore(
    useShallow((s) => {
      const selected = {} as Pick<DeviceInventoryState, Sources[number]>;
      for (const source of sourceList) {
        (selected as Partial<DeviceInventoryState>)[source] = s[
          source
        ] as never;
      }
      return selected;
    }),
  );

  const refresh = useCallback(async () => {
    const results = await Promise.allSettled(
      sourceList.map((source) =>
        fetchInventorySource(source, {
          hfToken,
          tokenFingerprint,
          inventoryVersion,
          force: true,
        }),
      ),
    );
    for (const [index, result] of results.entries()) {
      const source = sourceList[index];
      if (source && result.status === "rejected") {
        logInventorySourceFailure(source, result.reason);
      }
    }
  }, [sourceList, hfToken, tokenFingerprint, inventoryVersion]);

  const refreshIfOlderThan = useCallback(
    async (maxAgeMs: number) => {
      const now = Date.now();
      const requests = sourceList.flatMap((source) => {
        const key = sourceRequestKey(
          source,
          inventoryVersion,
          tokenFingerprint,
        );
        const current = useDeviceInventoryStore.getState()[source];
        const decision = inventoryRefreshDecision(current, key, now, maxAgeMs);
        if (decision === "reuse") return [];
        return [
          {
            source,
            request: fetchInventorySource(source, {
              hfToken,
              tokenFingerprint,
              inventoryVersion,
              force: decision === "refresh",
            }),
          },
        ];
      });
      const results = await Promise.allSettled(
        requests.map(({ request }) => request),
      );
      for (const [index, result] of results.entries()) {
        if (result.status === "rejected") {
          const source = requests[index]?.source;
          if (source) logInventorySourceFailure(source, result.reason);
        }
      }
    },
    [sourceList, hfToken, tokenFingerprint, inventoryVersion],
  );

  useEffect(() => {
    if (!enabled) {
      return;
    }
    for (const source of sourceList) {
      fetchInventorySource(source, {
        hfToken,
        tokenFingerprint,
        inventoryVersion,
      }).catch((error) => logInventorySourceFailure(source, error));
    }
  }, [enabled, sourceList, hfToken, tokenFingerprint, inventoryVersion]);

  return {
    ...state,
    upToDate: sourceList.every(
      (source) =>
        state[source as Sources[number]].key ===
        sourceRequestKey(source, inventoryVersion, tokenFingerprint),
    ),
    refresh,
    refreshIfOlderThan,
  } as UseDeviceInventoryResult<Sources>;
}
