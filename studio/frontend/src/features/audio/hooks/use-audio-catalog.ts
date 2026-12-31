// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useMemo, useRef, useSyncExternalStore } from "react";
import { visibleInterval } from "../../../lib/visible-interval";
import { useInventoryVersion } from "../../hub/stores/inventory-events";
import { fetchAudioCatalog, searchAudioModels } from "../api";
import {
  type AudioCatalogSnapshot,
  type AudioSearchSnapshot,
  catalogWithFound,
  createAudioCatalogStore,
  createAudioSearchStore,
} from "../audio-catalog-rows";
import { type AudioSttEngine, sttEngineForRepoId } from "../catalog";
import { catalogKey } from "../model-tools";

const store = createAudioCatalogStore(fetchAudioCatalog);
const found = createAudioSearchStore(searchAudioModels);
const looked = createAudioSearchStore(searchAudioModels);
const CATALOG_POLL_MS = 30_000;

export const audioCatalogNow = () =>
  catalogWithFound(store.getSnapshot().byId, found.getSnapshot().byId, looked.getSnapshot().byId);

export const sttEngineOf = (id: string, isGguf?: boolean | null): AudioSttEngine =>
  audioCatalogNow().get(catalogKey(id))?.supported
    ? "audiocpp"
    : sttEngineForRepoId(id, isGguf);

export function useAudioCatalog(enabled: boolean): AudioCatalogSnapshot {
  const snapshot = useSyncExternalStore(store.subscribe, store.getSnapshot);
  const search = useSyncExternalStore(found.subscribe, () => found.getSnapshot().byId);
  const lookup = useSyncExternalStore(looked.subscribe, () => looked.getSnapshot().byId);
  useEffect(() => {
    if (!enabled) return;
    void store.refresh();
    // The page stays mounted, so poll.
    return visibleInterval(() => void store.refresh(), CATALOG_POLL_MS);
  }, [enabled]);
  const inventory = useInventoryVersion();
  const seen = useRef(inventory);
  useEffect(() => {
    if (!enabled || seen.current === inventory) return;
    seen.current = inventory;
    void store.refresh(true);
  }, [enabled, inventory]);
  return useMemo(
    () => ({ ...snapshot, byId: catalogWithFound(snapshot.byId, search, lookup) }),
    [snapshot, search, lookup],
  );
}

export function useAudioSearch(query: string | null): AudioSearchSnapshot {
  const snapshot = useSyncExternalStore(found.subscribe, found.getSnapshot);
  useEffect(() => {
    if (query !== null) void found.search(query);
  }, [query]);
  return snapshot;
}

export const searchAudioAgain = (query: string) => void found.search(query);

export function useAudioModelLookup(id: string | null): void {
  useEffect(() => {
    if (id) void looked.search(id);
  }, [id]);
}
