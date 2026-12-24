// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { createWakeDedupe } from "@/lib/wake-dedupe";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type ModelRuntime,
  subscribeModelLifecycle,
} from "@/lib/model-lifecycle-events";
// eslint-disable-next-line no-restricted-imports -- Leaf module; the npu index pulls in its React views.
import { useNpuDisplayNames } from "@/features/npu/use-npu-display-name";
import { ejectLoadedModel, readLoadedModels } from "./loaded-models-api";
import {
  type LoadedModelEntry,
  type LoadedModelSource,
  loadedModelLabel,
  sameLoadedModels,
  shortModelLabel,
  withPendingLoads,
} from "./loaded-models-sources";

const POLL_INTERVAL_MS = 5000;

const NO_ENTRIES: LoadedModelEntry[] = [];

const ALL_SOURCES: LoadedModelSource[] = [
  "chat",
  "image",
  "video",
  "stt",
  "embedding",
];

// A TTS load takes the chat slot and the chat unload releases it.
function sourceForRuntime(runtime: ModelRuntime): LoadedModelSource {
  return runtime === "tts" || runtime === "translate" || runtime === "character" ? "chat" : runtime;
}

export type UseLoadedModels = {
  entries: LoadedModelEntry[];
  /** Polled rows even while the card is closed, so it can reopen on a load it was not told about. */
  polledEntries: LoadedModelEntry[];
  ejecting: ReadonlySet<string>;
  heldByOther: boolean;
  statusUnavailable: boolean;
  eject: (entry: LoadedModelEntry) => Promise<void>;
  refresh: () => void;
};

/**
 * `enabled` controls showing; `track` controls recording announced loads. A closed card still
 * tracks; only the Settings toggle turns tracking off.
 */
export function useLoadedModels(
  enabled: boolean,
  track: boolean = enabled,
): UseLoadedModels {
  const t = useT();
  const [polled, setEntries] = useState<LoadedModelEntry[]>([]);
  const [heldByOther, setHeldByOther] = useState(false);
  const [statusUnavailable, setStatusUnavailable] = useState(false);
  // Mirrors polled rows for the read below, so refresh does not rebuild on every poll.
  const polledRef = useRef<LoadedModelEntry[]>(NO_ENTRIES);
  // Reported empty rather than cleared, avoiding a setState in an effect.
  const [pending, setPending] = useState<Map<LoadedModelSource, string | null>>(
    () => new Map(),
  );
  const npuName = useNpuDisplayNames(false);
  // Labels only: eject and reload still route on the Lemonade id in `name`.
  const named = useMemo(() => {
    let changed = false;
    const out = polled.map((entry) => {
      const label =
        entry.source === "chat" && !entry.label ? npuName(entry.name) : null;
      if (!label) return entry;
      changed = true;
      return { ...entry, label };
    });
    return changed ? out : polled;
  }, [polled, npuName]);
  const entries = enabled ? withPendingLoads(named, pending) : NO_ENTRIES;
  const [ejecting, setEjecting] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  const inFlightRef = useRef(false);
  const mountedRef = useRef(true);
  // Bumped on eject so an older in-flight read cannot restore the ejected row.
  const generationRef = useRef(0);
  // Remember a refresh requested mid-read so an eject's trailing refresh is not swallowed.
  const pendingRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  // Retired only after a read lands, so the row never blinks out in the gap.
  const settledRef = useRef<Set<LoadedModelSource>>(new Set());
  /** Unreadable sources stay settled; a failed request must not drop a just-loaded row. */
  const retireSettled = useCallback((unreadable: LoadedModelSource[] = []) => {
    if (settledRef.current.size === 0) return;
    const done = [...settledRef.current].filter(
      (source) => !unreadable.includes(source),
    );
    if (done.length === 0) return;
    settledRef.current = new Set(
      [...settledRef.current].filter((source) => !done.includes(source)),
    );
    setPending((prev) => {
      const next = new Map(prev);
      for (const source of done) next.delete(source);
      return next.size === prev.size ? prev : next;
    });
  }, []);

  const refreshRef = useRef<() => void>(() => {});
  const refresh = useCallback(() => {
    // Keyed on recording, not showing: API loads raise no event, so a closed card keeps polling.
    if (!track) return;
    if (inFlightRef.current) {
      pendingRef.current = true;
      return;
    }
    inFlightRef.current = true;
    const generation = generationRef.current;
    // A source that fails to answer keeps its rows rather than reading as empty.
    let unreadable: LoadedModelSource[] = [];
    void readLoadedModels(polledRef.current)
      .then((next) => {
        unreadable = next.unreadable;
        if (mountedRef.current && generation === generationRef.current) {
          setEntries((prev) =>
            sameLoadedModels(prev, next.entries) ? prev : next.entries,
          );
          setHeldByOther(next.heldByOther);
          setStatusUnavailable(unreadable.includes("chat"));
        }
      })
      .catch(() => {
        unreadable = ALL_SOURCES;
        if (mountedRef.current && generation === generationRef.current) setStatusUnavailable(true);
      })
      .finally(() => {
        inFlightRef.current = false;
        if (pendingRef.current) {
          pendingRef.current = false;
          refreshRef.current();
          return;
        }
        if (mountedRef.current) retireSettled(unreadable);
      });
  }, [track, retireSettled]);
  useEffect(() => {
    polledRef.current = polled;
  }, [polled]);
  useEffect(() => {
    refreshRef.current = refresh;
  }, [refresh]);

  // Once recording stops, terminal events are missed and optimistic rows could never retire, so
  // drop them. Adjusted during render so stale rows never reach the DOM.
  const [wasTracking, setWasTracking] = useState(track);
  if (wasTracking !== track) {
    setWasTracking(track);
    if (!track && pending.size > 0) setPending(new Map());
  }

  // The load call announces itself, so the row and the toast appear together
  // and a finished load is re-read at once instead of on the next tick.
  useEffect(() => {
    if (!track) return;
    return subscribeModelLifecycle(({ runtime, loading, model }) => {
      const source = sourceForRuntime(runtime);
      if (loading) {
        settledRef.current.delete(source);
        setPending((prev) => new Map(prev).set(source, model));
        return;
      }
      // Kept until a read answers, or the row blinks out in the gap.
      settledRef.current.add(source);
      refresh();
    });
  }, [track, refresh]);

  useEffect(() => {
    if (!track) return;
    refresh();
    const timer = window.setInterval(() => {
      if (document.hidden) return;
      refresh();
    }, POLL_INTERVAL_MS);
    const isFreshWake = createWakeDedupe();
    const onWake = () => {
      if (!document.hidden && isFreshWake()) refresh();
    };
    window.addEventListener("focus", onWake);
    document.addEventListener("visibilitychange", onWake);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener("focus", onWake);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, [track, refresh]);

  const eject = useCallback(
    async (entry: LoadedModelEntry) => {
      setEjecting((prev) => new Set(prev).add(entry.id));
      const label = loadedModelLabel(entry);
      try {
        const outcome = await ejectLoadedModel(entry);
        if (outcome.status === "declined") return;
        if (outcome.status === "stillResident") {
          toast.warning(
            t("floatingPanels.loadedModels.toastStillResident", {
              model: shortModelLabel(outcome.model),
            }),
          );
        } else if (outcome.status === "unverified") {
          toast.warning(
            t("floatingPanels.loadedModels.toastUnverified", { model: label }),
          );
        } else if (outcome.status === "alreadyFree") {
          // Nothing unloaded, so no eject toast; the row still goes as its memory is free.
          toast.info(
            t("floatingPanels.loadedModels.toastAlreadyFree", { model: label }),
          );
          generationRef.current += 1;
          if (mountedRef.current) {
            setEntries((prev) => prev.filter((row) => row.id !== entry.id));
          }
        } else if (outcome.status === "replaced") {
          toast.info(
            t("floatingPanels.loadedModels.toastReplaced", {
              model: label,
              resident: shortModelLabel(outcome.resident),
            }),
          );
        } else {
          toast.success(
            t("floatingPanels.loadedModels.toastEjected", { model: label }),
          );
          // Drop the row now so it is not offered again; an in-flight read would restore it.
          generationRef.current += 1;
          if (mountedRef.current) {
            setEntries((prev) => prev.filter((row) => row.id !== entry.id));
          }
        }
      } catch (error: unknown) {
        toast.error(
          error instanceof Error
            ? error.message
            : t("floatingPanels.loadedModels.toastFailed", { model: label }),
        );
      } finally {
        if (mountedRef.current) {
          setEjecting((prev) => {
            const next = new Set(prev);
            next.delete(entry.id);
            return next;
          });
        }
        refresh();
      }
    },
    [refresh, t],
  );

  return {
    entries,
    polledEntries: named,
    ejecting,
    heldByOther: enabled && heldByOther,
    statusUnavailable,
    eject,
    refresh,
  };
}
