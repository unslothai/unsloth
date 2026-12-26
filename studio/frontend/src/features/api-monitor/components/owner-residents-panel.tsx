// SPDX-License-Identifier: AGPL-3.0-only

import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { ejectOwnerChatResident } from "@/features/chat";
import { notifyModelLifecycle } from "@/lib/model-lifecycle-events";
import { useCallback, useEffect, useRef, useState } from "react";

type Resident = {
  id: string;
  model: string;
  variant: string | null;
  loaded_by: string | null;
  shared_with: string[];
  active_requests: number;
  active_accounts: string[];
};

const ENDPOINT = "/api/inference/owner-residents";

export function OwnerResidentsPanel() {
  const [models, setModels] = useState<Resident[] | null>(null);
  const [readError, setReadError] = useState<string | null>(null);
  const [ejectError, setEjectError] = useState<string | null>(null);
  const [ejecting, setEjecting] = useState<string | null>(null);
  const inFlight = useRef<AbortController | null>(null);

  const refresh = useCallback(async () => {
    inFlight.current?.abort();
    const controller = new AbortController();
    inFlight.current = controller;
    try {
      const response = await authFetch(ENDPOINT, { signal: controller.signal });
      if (!response.ok) throw new Error(await readFastApiError(response));
      const data: { models: Resident[] } = await response.json();
      if (!controller.signal.aborted) {
        setModels(data.models);
        setReadError(null);
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        setReadError(error instanceof Error ? error.message : "Could not read loaded models.");
      }
    }
  }, []);

  useEffect(() => {
    const initial = window.setTimeout(() => void refresh(), 0);
    const timer = window.setInterval(() => {
      if (!document.hidden) void refresh();
    }, 5000);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(timer);
      inFlight.current?.abort();
    };
  }, [refresh]);

  async function eject(model: Resident) {
    setEjectError(null);
    setEjecting(model.id);
    try {
      await ejectOwnerChatResident(model.id);
      setModels((current) => current?.filter((row) => row.id !== model.id) ?? null);
      notifyModelLifecycle({ runtime: "chat", loading: false, model: null });
    } catch (error) {
      setEjectError(error instanceof Error ? error.message : "Could not eject the model.");
    } finally {
      setEjecting(null);
      void refresh();
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <h2 className="text-ui-13 font-medium">Chat models across accounts</h2>
      {readError || ejectError ? (
        <p role="alert" className="text-ui-12 text-muted-foreground">
          {ejectError ?? readError}
        </p>
      ) : null}
      {!readError && models === null ? (
        <p role="status" className="text-ui-12 text-muted-foreground">Checking loaded models…</p>
      ) : null}
      {!readError && models?.length === 0 ? (
        <p className="text-ui-12 text-muted-foreground">No chat models loaded.</p>
      ) : null}
      {models?.length ? (
        <ul className="flex flex-col gap-2">
          {models.map((model) => (
            <li key={model.id} className="flex items-center justify-between gap-3">
              <div className="min-w-0">
                <p className="break-words text-ui-13">
                  {model.model}{model.variant ? ` · ${model.variant}` : ""}
                </p>
                <p className="break-words text-ui-12 text-muted-foreground">
                  {model.loaded_by ? `Loaded by ${model.loaded_by}` : "Loader unknown"}
                  {model.shared_with.length ? ` · Shared with ${model.shared_with.join(", ")}` : ""}
                  {model.active_accounts.length ? ` · In use by ${model.active_accounts.join(", ")}` : ""}
                </p>
              </div>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={Boolean(readError || ejecting || model.active_requests)}
                aria-label={`Eject ${model.model}`}
                onClick={() => void eject(model)}
              >
                {ejecting === model.id ? "Ejecting…" : model.active_requests ? "In use" : "Eject"}
              </Button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
