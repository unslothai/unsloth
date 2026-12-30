// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";
import type { DiffusionDownloadPlan } from "@/features/images/api";
import { getAudioDownloadPlan } from "@/features/audio/api";
import {
  engineModelKey,
  engineRequestField,
  otherEnginePlan,
  readEngineChoices,
  withEngineChoice,
} from "@/features/images/lib/engine-choice";
import { diffusionFileKind } from "@/lib/diffusion-route-pick";
import { toast } from "@/lib/toast";
import { useInventoryVersion } from "../stores/inventory-events";
import { useHfTokenStore } from "../stores/hf-token-store";
import { inFlightMediaDownloadPlan } from "../lib/media-download-plan";
import {
  additionalAssetDownloads,
  selectDownloadEntries,
} from "../download-manager/required-assets";
import { RequiredAssetsDownloadDialog } from "../download-manager/required-assets-dialog";
import { enqueueHubDownload } from "../download-manager/use-hub-download-queue";
import type { StagedDownloadEntry } from "../download-manager/use-staged-download";
export type AssetRuntime = "images" | "video" | "audio";

class NoEnginePackageError extends Error {}

interface EngineDownloads {
  value: string;
  planned: string;
  entries: Record<string, StagedDownloadEntry[]>;
}

const DENSE = { transformer_quant: "none", text_encoder_quant: "none" } as const;

export function useRequiredAssetsDownload({
  repoId,
  filename,
  runtime,
  modelLabel,
}: {
  repoId: string;
  filename?: string;
  runtime?: AssetRuntime;
  modelLabel?: string;
}) {
  const token = useHfTokenStore((s) => s.token);
  const [checking, setChecking] = useState(false);
  const [pending, setPending] = useState<StagedDownloadEntry[] | null>(null);
  const [engines, setEngines] = useState<EngineDownloads | null>(null);
  const inventoryVersion = useInventoryVersion();
  const sequence = useRef(0);
  const starting = useRef(false);
  const engineKey = runtime === "images" && diffusionFileKind(filename) === "gguf" ? engineModelKey(repoId, filename) : "";
  const fetchPlan = useCallback(async (inventory: number, dense = false, engine?: "diffusers" | "sd_cpp") => {
    const body = {
      model_path: repoId,
      gguf_filename: filename,
      model_kind: diffusionFileKind(filename),
      hf_token: token || undefined,
      ...(dense && DENSE),
      // The Images page loads this file with the engine it was last given.
      ...(engineKey && { engine: engine ?? engineRequestField(readEngineChoices()[engineKey]) }),
    };
    const result =
      runtime === "audio"
        ? await getAudioDownloadPlan(repoId, token || undefined)
        : await inFlightMediaDownloadPlan(
            runtime === "video" ? "video" : "images",
            body,
            inventory,
          );
    const resultPlan: DiffusionDownloadPlan = result;
    if (resultPlan.plan_failed)
      throw new Error(
        "Required file information is incomplete. Please try again.",
      );
    if (resultPlan.incompatible_reason)
      throw resultPlan.incompatible_code === "no-engine-package"
        ? new NoEnginePackageError(resultPlan.incompatible_reason)
        : new Error(resultPlan.incompatible_reason);
    return resultPlan;
  }, [repoId, filename, token, runtime, engineKey]);
  const cached = useRef<{
    fetch: typeof fetchPlan;
    inventory: number;
    expires: number;
    promise: ReturnType<typeof fetchPlan>;
  } | null>(null);
  const resolvePlan = useCallback(() => {
    const previous = cached.current;
    if (
      previous &&
      previous.fetch === fetchPlan &&
      previous.inventory === inventoryVersion &&
      previous.expires > Date.now()
    )
      return previous.promise;
    const record = {
      fetch: fetchPlan,
      inventory: inventoryVersion,
      expires: Date.now() + 30_000,
      promise: fetchPlan(inventoryVersion),
    };
    cached.current = record;
    void record.promise.catch(() => {
      if (cached.current === record) cached.current = null;
    });
    return record.promise;
  }, [fetchPlan, inventoryVersion]);
  const [installed, setInstalled] = useState<{ plan: typeof resolvePlan } | null>(null);
  // Undefined while it is asked for, null when there is none to show.
  const [known, setKnown] = useState<{ asked: typeof resolvePlan; plan: DiffusionDownloadPlan | null } | null>(null);
  const [note, setNote] = useState<{ plan: typeof resolvePlan; text: string } | null>(null);
  useEffect(() => {
    if (!runtime) return;
    let current = true;
    const timer = window.setTimeout(() => {
      void resolvePlan()
        .then((plan) => {
          if (current) setKnown({ asked: resolvePlan, plan });
          if (current && plan.memory_notice)
            setNote({ plan: resolvePlan, text: plan.memory_notice });
          if (!current || !filename || diffusionFileKind(filename) !== "single_file") return;
          const missing = plan.entries.some(
            (entry) => entry.repo_id === repoId && entry.files.includes(filename),
          );
          setInstalled(missing ? null : { plan: resolvePlan });
        })
        .catch((e: unknown) => {
          if (current) setKnown({ asked: resolvePlan, plan: null });
          if (current && e instanceof NoEnginePackageError)
            setNote({ plan: resolvePlan, text: e.message });
        });
    }, 200);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [resolvePlan, runtime, repoId, filename]);
  useEffect(() => {
    ++sequence.current;
    setPending(null);
    setChecking(false);
    starting.current = false;
    return () => {
      ++sequence.current;
    };
  }, [fetchPlan, runtime]);
  const request = async (fallback: () => void, dense = false) => {
    if (!runtime) {
      fallback();
      return;
    }
    if (starting.current) return;
    starting.current = true;
    setChecking(true);
    const id = ++sequence.current;
    try {
      const p = await (dense ? fetchPlan(inventoryVersion, true) : resolvePlan());
      if (sequence.current !== id) return;
      if (!dense) setKnown({ asked: resolvePlan, plan: p });
      const staged = (plan: DiffusionDownloadPlan) => plan.entries.map((e) => ({
        repoId: e.repo_id,
        files: e.files,
        bytes: e.bytes,
        ggufFilename: e.gguf_filename,
        checkpoint:
          e.checkpoint ??
          (filename ? e.files.includes(filename) : e.repo_id === repoId),
      }));
      const entries = staged(p);
      if (additionalAssetDownloads(entries).length) {
        const other = engineKey
          ? await otherEnginePlan(p.engine, async (engine) => ({
              plan: await fetchPlan(inventoryVersion, false, engine),
            }))
          : null;
        if (sequence.current !== id) return;
        setEngines(
          other && p.engine && other.plan.engine
            ? { value: p.engine, planned: p.engine, entries: { [p.engine]: entries, [other.plan.engine]: staged(other.plan) } }
            : null,
        );
        setPending(entries);
      }
      else if (entries.length)
        enqueueHubDownload(entries, { repoId, filename });
      else if (p.required_bytes)
        toast.success("Nothing left to download", { description: "This model has all it needs on this PC." });
      else fallback();
    } catch (e) {
      if (sequence.current !== id) return;
      toast.error(
        e instanceof NoEnginePackageError
          ? "This file cannot run on this PC"
          : "Could not check required files",
        { description: e instanceof Error ? e.message : "Please try again." },
      );
    } finally {
      if (sequence.current === id) {
        starting.current = false;
        setChecking(false);
      }
    }
  };
  return {
    checking,
    plan: known?.asked === resolvePlan ? known.plan : undefined,
    readDensePlan: () => fetchPlan(inventoryVersion, true),
    checkpointInstalled: installed?.plan === resolvePlan,
    hostNote: note?.plan === resolvePlan ? note.text : null,
    request,
    dialog: (
      <RequiredAssetsDownloadDialog
        entries={pending}
        checking={checking}
        engines={engines && {
          value: engines.value,
          entries: engines.entries,
          onChange: (value) => {
            setEngines({ ...engines, value });
            setPending(engines.entries[value]);
          },
        }}
        modelLabel={modelLabel ?? repoId}
        onCancel={() => {
          ++sequence.current;
          starting.current = false;
          setChecking(false);
          setPending(null);
        }}
        onConfirm={(include) => {
          if (engines && engines.value !== engines.planned)
            withEngineChoice(readEngineChoices(), engineKey, engines.value as "diffusers" | "sd_cpp");
          if (pending)
            enqueueHubDownload(selectDownloadEntries(pending, include), {
              repoId,
              filename,
            });
          setPending(null);
        }}
      />
    ),
  };
}
