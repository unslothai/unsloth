// SPDX-License-Identifier: AGPL-3.0-only

import {
  AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent,
  AlertDialogDescription, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { ejectOwnerChatResident } from "@/features/chat";
import { formatBytesGiB } from "@/lib/memory/format";
import { notifyModelLifecycle } from "@/lib/model-lifecycle-events";
import { useCallback, useEffect, useRef, useState } from "react";

type Portion = { bytes: number | null; percent: number | null };

type ResidentUsage = {
  vram: Portion;
  unified_memory: boolean;
  dram: Portion;
  disk: Portion;
  cpu_percent: number | null;
  gpu_compute: { gpu: number; percent: number }[];
};

type Resident = {
  id: string;
  model: string;
  variant: string | null;
  loaded_by: string | null;
  shared_with: string[];
  active_requests: number;
  active_accounts: string[];
  usage?: ResidentUsage | null;
};

const ENDPOINT = "/api/inference/owner-residents";

function percent(value: number | null | undefined): string {
  if (value == null) return "—";
  if (value > 0 && value < 0.1) return "<0.1%";
  return `${Number(value.toFixed(1))}%`;
}

function capacity(value: Portion | undefined): string {
  if (value?.bytes == null) return "—";
  const bytes = formatBytesGiB(value.bytes);
  return value.percent == null ? bytes : `${bytes} · ${percent(value.percent)}`;
}

function UsageStat({ label, value, title }: { label: string; value: string; title: string }) {
  return (
    <div title={title} className="min-w-0">
      <dt className="text-ui-11 text-muted-foreground">{label}</dt>
      <dd className="break-words text-ui-12 tabular-nums">{value}</dd>
    </div>
  );
}

function ModelUsage({ usage }: { usage?: ResidentUsage | null }) {
  const gpu = usage?.gpu_compute ?? [];
  return (
    <dl className="grid grid-cols-2 gap-x-3 gap-y-2 rounded-md bg-muted/40 px-2.5 py-2 sm:grid-cols-3 lg:grid-cols-5">
      <UsageStat
        label="VRAM"
        value={usage?.unified_memory ? "Shared with DRAM" : capacity(usage?.vram)}
        title="Device buffers and percentage of the capacity of the GPUs holding them, when known."
      />
      <UsageStat
        label={usage?.unified_memory ? "DRAM · unified" : "DRAM"}
        value={capacity(usage?.dram)}
        title="Resident process memory as a share of total RAM capacity. Shared process pages may overlap."
      />
      <UsageStat
        label="SSD / disk"
        value={capacity(usage?.disk)}
        title="Logical model file size as a share of the containing volumes. Files may be shared across models."
      />
      <UsageStat
        label="CPU compute"
        value={percent(usage?.cpu_percent)}
        title="Average share of all logical CPU capacity since the previous sample."
      />
      <UsageStat
        label="GPU compute"
        value={gpu.length ? gpu.map(({ gpu, percent: share }) => `GPU ${gpu} ${percent(share)}`).join(" · ") : "—"}
        title="Per-device compute activity for the model's processes. Available on supported NVIDIA drivers."
      />
    </dl>
  );
}

export function OwnerResidentsPanel() {
  const [models, setModels] = useState<Resident[] | null>(null);
  const [readError, setReadError] = useState<string | null>(null);
  const [ejectError, setEjectError] = useState<string | null>(null);
  const [confirmEject, setConfirmEject] = useState<Resident | null>(null);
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

  async function eject(model: Resident, force = false) {
    setEjectError(null);
    setEjecting(model.id);
    try {
      await ejectOwnerChatResident(model.id, force);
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
      <AlertDialog open={confirmEject !== null} onOpenChange={(open) => { if (!open) setConfirmEject(null); }}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Force eject this model?</AlertDialogTitle>
            <AlertDialogDescription>
              Ejecting {confirmEject?.model} stops requests still using this instance. Users may receive an incomplete response.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Keep model loaded</AlertDialogCancel>
            <AlertDialogAction onClick={() => { if (confirmEject) void eject(confirmEject, true); }}>
              Force eject
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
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
            <li key={model.id} className="flex flex-col gap-2 py-1">
              <div className="flex items-start justify-between gap-3">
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
                  disabled={Boolean(readError || ejecting)}
                  aria-label={`${model.active_requests ? "Force eject" : "Eject"} ${model.model}`}
                  onClick={() => model.active_requests ? setConfirmEject(model) : void eject(model)}
                >
                  {ejecting === model.id ? "Ejecting…" : model.active_requests ? "Force eject" : "Eject"}
                </Button>
              </div>
              <ModelUsage usage={model.usage} />
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
