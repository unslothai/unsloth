// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";

import { authFetch } from "@/features/auth";
import { REMOTE_UNSLOTH_PROVIDER_TYPE } from "@/features/chat/provider-types";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { refreshImageConnections } from "./connected-models-api";
import { parseExternalModelId } from "@/features/chat/external-providers";
import type { ComputerLoad, ComputerModels } from "./lib/computer-models";
import type { ImageConnections } from "./lib/connected-models";

const COMPUTERS = "/api/inference/images/computers";
const LOAD_POLL_MS = 1_000;
/** The computer whose load this tab follows, so that a reload also hears of one that ended meanwhile. */
const FOLLOWED = "unsloth_images_computer_load";

function followedHere(): string | null {
  try {
    return sessionStorage.getItem(FOLLOWED);
  } catch {
    return null;
  }
}

function follow(providerId: string | null): void {
  try {
    if (providerId) sessionStorage.setItem(FOLLOWED, providerId);
    else sessionStorage.removeItem(FOLLOWED);
  } catch {
    // Only a reload in the middle of a load misses it.
  }
}

const loadUrl = (providerId: string) => `${COMPUTERS}/load?provider_id=${encodeURIComponent(providerId)}`;

async function answered(response: Response): Promise<ComputerLoad | null> {
  if (!response.ok) throw new Error(await readFastApiError(response, "The model could not be loaded there."));
  return (await response.json()) as ComputerLoad | null;
}

function stopLoad({ provider_id, load_id }: ComputerLoad): void {
  if (load_id)
    void authFetch(`${loadUrl(provider_id)}&load_id=${encodeURIComponent(load_id)}`, { method: "DELETE" }).catch(() => {});
}

/** `null` until the first answer. Read when asked for, as the other computer looks through its disk. */
export function useComputerModels(): { computers: ComputerModels[] | null; look: () => void } {
  const connected = useExternalProvidersStore((s) =>
    s.providers.some((p) => p.providerType === REMOTE_UNSLOTH_PROVIDER_TYPE),
  );
  const [computers, setComputers] = useState<ComputerModels[] | null>(null);
  const asked = useRef(0);
  const look = useCallback(() => {
    if (!connected) return;
    const ask = ++asked.current;
    void authFetch(`${COMPUTERS}/models`)
      .then(async (response) => (response.ok ? ((await response.json()).computers as ComputerModels[]) : []))
      .catch(() => [])
      .then((found) => {
        if (ask === asked.current) setComputers(found);
      });
  }, [connected]);
  return { computers: connected ? computers : [], look };
}

export interface ComputerLoadControl {
  load: ComputerLoad | null;
  /** False after a reload, until it is known whether the pick is still being loaded. */
  known: boolean;
  /** The last one, when it ended without a model; until the next pick. */
  failed: ComputerLoad | null;
  start: (providerId: string, model: { id: string; label: string }) => void;
  cancel: () => void;
  dismiss: () => void;
}

export function useComputerLoad(
  picked: string | null,
  onEnd: (load: ComputerLoad, connections: ImageConnections) => void,
): ComputerLoadControl {
  const [known, setKnown] = useState(() => !parseExternalModelId(picked)?.providerId);
  const [load, setLoad] = useState<ComputerLoad | null>(null);
  // Until this Unsloth has taken the order there is nothing to follow or to cancel.
  const [asking, setAsking] = useState(false);
  const cancelled = useRef(false);
  const restoring = useRef(true);
  const [failed, setFailed] = useState<ComputerLoad | null>(null);
  const ended = useRef(onEnd);
  useEffect(() => {
    ended.current = onEnd;
  });

  const finish = useCallback(async (last: ComputerLoad) => {
    const connections = await refreshImageConnections(last.provider_id);
    ended.current(last, connections);
    setFailed(last.phase === "ready" ? null : last);
    setLoad(null);
    follow(null);
  }, []);

  const start = useCallback(
    (providerId: string, model: { id: string; label: string }) => {
      const asked: ComputerLoad = {
        load_id: null,
        provider_id: providerId,
        model: model.id,
        label: model.label,
        phase: "loading",
        fraction: null,
        message: null,
        error: null,
      };
      setFailed(null);
      setLoad(asked);
      setAsking(true);
      cancelled.current = false;
      restoring.current = false;
      setKnown(true);
      follow(providerId);
      authFetch(`${COMPUTERS}/load`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider_id: providerId, model: model.id }),
      })
        .then(answered)
        .then((going) => {
          setLoad(going ?? asked);
          if (cancelled.current && going) stopLoad(going);
        })
        .catch((error: unknown) =>
          finish({ ...asked, phase: "error", error: error instanceof Error ? error.message : String(error) }),
        )
        .finally(() => setAsking(false));
    },
    [finish],
  );

  const cancel = useCallback(() => {
    cancelled.current = true;
    if (load) stopLoad(load);
  }, [load]);

  // After a reload the load goes on there: follow it again.
  const pickedOnMount = useRef(picked);
  useEffect(() => {
    const followed = followedHere();
    const providerId = followed ?? parseExternalModelId(pickedOnMount.current)?.providerId;
    if (!providerId) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let stopped = false;
    const ask = async () => {
      let going: ComputerLoad | null = null;
      try {
        const response = await authFetch(loadUrl(providerId));
        if (response.status >= 500) throw new Error(String(response.status));
        if (response.ok) going = (await response.json()) as ComputerLoad | null;
      } catch {
        if (!stopped && restoring.current) timer = setTimeout(ask, LOAD_POLL_MS);
        return;
      }
      if (stopped || !restoring.current) return;
      restoring.current = false;
      setKnown(true);
      if (going?.phase === "loading") {
        follow(providerId);
        setLoad(going);
      } else if (going && followed) {
        setLoad(going);
        void finish(going);
      } else follow(null);
    };
    void ask();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [finish]);

  useEffect(() => {
    if (load?.phase !== "loading" || asking) return;
    let stopped = false;
    const timer = setTimeout(async () => {
      let next: ComputerLoad;
      try {
        next = (await answered(await authFetch(loadUrl(load.provider_id)))) ?? {
          ...load,
          phase: "error",
          error: "Unsloth was restarted here, so the load is no longer followed.",
        };
      } catch {
        next = { ...load };
      }
      if (stopped) return;
      if (next.phase === "loading") setLoad(next);
      else void finish(next);
    }, LOAD_POLL_MS);
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [load, asking, finish]);

  return { load, known, failed, start, cancel, dismiss: useCallback(() => setFailed(null), []) };
}
