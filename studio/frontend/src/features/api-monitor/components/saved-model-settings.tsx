// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { Spinner } from "@/components/ui/spinner";
import { cn } from "@/lib/utils";
import {
  type ApiModelOverride,
  type ApiModelOverrides,
  fetchModelOverrides,
  putModelOverride,
} from "@/features/model-picker/api/model-overrides";
import {
  type EngineStatus,
  listEngines,
} from "@/features/model-picker/api/engines";
import { engineDisplayName } from "@/lib/managed-engine";
import { forgetPerModelConfigsForOverrideKeys } from "@/features/model-picker/model-config/saved-run-settings";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactElement,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { forgetModelOverride } from "../forget-model-override";
import { useSingleLine } from "../use-single-line";

function plural(count: number, noun: string): string {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

function describeOverride(
  override: ApiModelOverride,
  engines?: readonly EngineStatus[],
): string[] {
  const parts: string[] = [];
  if (override.engine && override.engine !== "auto") {
    parts.push(`engine ${engineDisplayName(override.engine, engines)}`);
  }
  if (override.engine_precision && override.engine_precision !== "auto") {
    parts.push(override.engine_precision);
  }
  if (override.engine_parallelism && override.engine_parallelism !== "tensor") {
    parts.push(`${override.engine_parallelism} parallel`);
  }
  if (override.engine_kv_cache_dtype === "fp8") {
    parts.push("FP8 KV cache");
  }
  if (override.engine_seed != null) {
    parts.push(`seed ${override.engine_seed}`);
  }
  if (override.engine_gpu_memory_utilization != null) {
    parts.push(
      `${Math.round(override.engine_gpu_memory_utilization * 100)}% GPU memory`,
    );
  }
  if (override.engine_mtp && override.engine_mtp !== "auto") {
    parts.push(`MTP ${override.engine_mtp}`);
  }
  if (override.engine_parallel_requests != null) {
    parts.push(`${plural(override.engine_parallel_requests, "parallel request")}`);
  }
  if (override.engine_vram_reserve_mib != null) {
    parts.push(`${override.engine_vram_reserve_mib} MiB GPU reserve`);
  }
  if (override.engine_yarn_factor != null) {
    parts.push(`YaRN ${override.engine_yarn_factor}x`);
  }
  if (override.load_in_4bit === false && (override.engine ?? "auto") === "auto") {
    parts.push("16-bit");
  }
  if (override.custom_context_length) {
    parts.push(`${override.custom_context_length.toLocaleString()} context`);
  }
  if (override.max_seq_length) {
    parts.push(`${override.max_seq_length.toLocaleString()} max seq`);
  }
  if (override.kv_cache_dtype) {
    parts.push(`KV ${override.kv_cache_dtype}`);
  }
  if (override.speculative_type) {
    parts.push(
      override.spec_draft_n_max
        ? `spec ${override.speculative_type} ×${override.spec_draft_n_max}`
        : `spec ${override.speculative_type}`,
    );
  }
  if (override.n_parallel) {
    parts.push(plural(override.n_parallel, "parallel slot"));
  }
  if (override.reasoning_budget !== undefined) {
    parts.push(`reasoning budget ${override.reasoning_budget}`);
  }
  if (override.reasoning_budget_message) {
    parts.push("custom reasoning budget message");
  }
  if (override.n_batch) {
    parts.push(`batch ${override.n_batch}`);
  }
  if (override.n_ubatch) {
    parts.push(`ubatch ${override.n_ubatch}`);
  }
  if (override.load_mode) {
    parts.push(`load ${override.load_mode}`);
  }
  if (override.spec_draft_cache_type) {
    parts.push(`draft KV ${override.spec_draft_cache_type}`);
  }
  // 0 is a valid choice for both, so compare against undefined.
  if (override.ctx_checkpoints !== undefined) {
    parts.push(plural(override.ctx_checkpoints, "checkpoint"));
  }
  if (override.cache_ram !== undefined) {
    parts.push(`cache RAM ${override.cache_ram} MiB`);
  }
  if (override.tensor_parallel) {
    parts.push("tensor parallel");
  }
  if (override.disable_vision) {
    parts.push("vision off");
  }
  if (override.gpu_memory_mode === "manual") {
    parts.push("manual GPU memory");
  }
  if (override.gpu_layers != null) {
    parts.push(plural(override.gpu_layers, "GPU layer"));
  }
  if (override.n_cpu_moe) {
    parts.push(`${plural(override.n_cpu_moe, "MoE layer")} on CPU`);
  }
  if (override.gpu_ids?.length) {
    parts.push(`GPU ${override.gpu_ids.join(", ")}`);
  }
  if (override.chat_template_override) {
    parts.push("custom chat template");
  }
  if (override.llama_extra_args?.length) {
    parts.push(override.llama_extra_args.join(" "));
  }
  return parts;
}

export function SavedModelSettingsPanel(): ReactElement {
  const [overrides, setOverrides] = useState<ApiModelOverrides | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [engines, setEngines] = useState<EngineStatus[]>();
  const [errorRef, errorSingle] = useSingleLine<HTMLDivElement>();
  const [emptyRef, emptySingle] = useSingleLine<HTMLParagraphElement>();
  const [forgetting, setForgetting] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  // Overlapping forgets refetch out of order; last issued must win or a removed row is repainted.
  const loadSeq = useRef(0);

  const load = useCallback(async () => {
    const seq = ++loadSeq.current;
    try {
      const next = await fetchModelOverrides();
      if (seq !== loadSeq.current) {
        return;
      }
      setOverrides(next);
      setError(null);
    } catch (err: unknown) {
      if (seq !== loadSeq.current) {
        return;
      }
      setError(
        err instanceof Error
          ? err.message
          : "Could not load saved model settings",
      );
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    let disposed = false;
    void listEngines().then(
      (rows) => {
        if (!disposed) setEngines(rows);
      },
      () => {},
    );
    return () => {
      disposed = true;
    };
  }, []);

  const forget = useCallback(
    async (overrideKey: string) => {
      setForgetting((prev) => new Set(prev).add(overrideKey));
      try {
        await forgetModelOverride(overrideKey, {
          listedKeys: Object.keys(overrides ?? {}),
          removeRemote: (modelId, ggufVariant) =>
            putModelOverride(modelId, ggufVariant, null),
          removeLocal: forgetPerModelConfigsForOverrideKeys,
          reload: load,
          onError: (message) => {
            toast.error(message);
          },
        });
      } finally {
        setForgetting((prev) => {
          const next = new Set(prev);
          next.delete(overrideKey);
          return next;
        });
      }
    },
    [load, overrides],
  );

  const entries = Object.entries(overrides ?? {});

  return (
    <section className="flex flex-col gap-3 pt-2">
      <div className="flex flex-col gap-1">
        <h2 className="text-ui-16 font-semibold tracking-[-0.01em] text-foreground">
          Saved load settings
        </h2>
        <p className="text-sm text-muted-foreground">
          Requests naming these models load them with their saved Run settings.
          Forgetting one also removes it from the picker.
        </p>
      </div>

      {error ? (
        <div
          ref={errorRef}
          className={cn(
            "border border-red-500/40 bg-red-500/5 px-4 py-3 text-sm text-red-600 dark:text-red-400",
            errorSingle ? "rounded-full" : "rounded-xl",
          )}
        >
          {error}
        </div>
      ) : overrides == null ? (
        <div className="flex flex-col gap-2">
          {[0, 1].map((i) => (
            <Skeleton key={i} className="h-14 w-full rounded-xl" />
          ))}
        </div>
      ) : entries.length === 0 ? (
        <p
          ref={emptyRef}
          className={cn(
            "border border-dashed border-border/80 px-4 text-center text-sm text-muted-foreground",
            emptySingle ? "rounded-full py-3" : "rounded-xl py-6",
          )}
        >
          No saved settings yet. Turn on &quot;Remember for this model&quot; in
          a model&apos;s Run settings and API loads will use them too.
        </p>
      ) : (
        <ul className="elevated-card flex flex-col divide-y divide-border/60 overflow-hidden bg-card dark:divide-background">
          {entries.map(([modelId, override]) => {
            const summary = describeOverride(override, engines);
            return (
              <li
                key={modelId}
                className="flex min-w-0 items-start gap-3 px-5 py-3.5"
              >
                <div className="flex min-w-0 flex-1 flex-col gap-1">
                  <span className="min-w-0 break-all font-mono text-ui-12 font-medium text-foreground">
                    {modelId}
                  </span>
                  <span className="min-w-0 break-words text-ui-11 text-muted-foreground">
                    {summary.length > 0 ? summary.join(" · ") : "App defaults"}
                  </span>
                </div>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  className="shrink-0 text-destructive hover:text-destructive"
                  aria-label={`Forget settings for ${modelId}`}
                  title="Forget these settings"
                  disabled={forgetting.has(modelId)}
                  onClick={() => void forget(modelId)}
                >
                  {forgetting.has(modelId) ? (
                    <Spinner label="Forgetting" />
                  ) : (
                    <HugeiconsIcon icon={TrashIcon} strokeWidth={1.75} />
                  )}
                </Button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}
