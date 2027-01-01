// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The setup column's footer: what Run will load and send, then the button. A live run reuses the rows.

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import {
  type InferenceStatusResponse,
  useChatRuntimeStore,
} from "@/features/chat";
import { cn } from "@/lib/utils";
import { ArrowRight01Icon, Rocket01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, useEffect, useState } from "react";
import { useChatSettings } from "../api/chat-base";
import { snapshotChatTurn } from "../api/chat-session";
import {
  type BaseSetting,
  type ChatFeatures,
  type Variant,
  chatFeaturesShort,
  chatFeaturesText,
  modelShort,
  SESSION_PROMPT_ID,
  pinnedFields,
  variedFields,
} from "../lib/bench-math";
import { useBenchmarksStore } from "../stores/benchmarks-store";
import { ErrorNote, MetaRow } from "./bench-parts";
import { DETAILS_POPOVER, RUN_BUTTON } from "./bench-ui";

/** What a chat-session turn would send with chat's settings right now, rebuilt as they change. */
function useChatSessionFeatures(on: boolean): ChatFeatures | null {
  const [features, setFeatures] = useState<ChatFeatures | null>(null);
  useEffect(() => {
    if (!on) {
      setFeatures(null);
      return;
    }
    let revision = 0;
    let timer: number | undefined;
    const read = () => {
      const current = ++revision;
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        snapshotChatTurn()
          .then((r) => current === revision && setFeatures(r.features))
          .catch(() => current === revision && setFeatures(null));
      }, 250);
    };
    // Only the settings a turn's request depends on; the store also changes on every status poll.
    const key = (st: ReturnType<typeof useChatRuntimeStore.getState>) =>
      JSON.stringify([
        st.params.checkpoint,
        st.params.systemPrompt,
        st.params.seed,
        st.loadedEngine,
        st.supportsTools,
        st.toolsEnabled,
        st.codeToolsEnabled,
        st.codeToolsDeclinedUnderFullAccess,
        st.mcpEnabledForChat,
        st.ragEnabled,
        st.deepResearchEnabled,
        st.permissionMode,
        st.supportsReasoning,
        st.reasoningEnabled,
        st.reasoningEffort,
        st.preserveThinking,
      ]);
    let last = key(useChatRuntimeStore.getState());
    read();
    const unsubscribe = useChatRuntimeStore.subscribe((st) => {
      const next = key(st);
      if (next === last) return;
      last = next;
      read();
    });
    return () => {
      revision++;
      window.clearTimeout(timer);
      unsubscribe();
    };
  }, [on]);
  return features;
}

const pinnedLabel = (v: string) =>
  /^\d+$/.test(v) ? Number(v).toLocaleString() : v;

/** Chat's Run Settings, with what these rows change or hold instead. */
export function SettingsList({
  settings,
  variants,
}: {
  settings: BaseSetting[];
  variants: Variant[];
}): ReactElement {
  const varied = variedFields(variants);
  const pinned = pinnedFields(variants);
  return (
    <div className="flex flex-col gap-1">
      {settings.map((b) => {
        const pin = pinned.get(b.field);
        const value = varied.has(b.field)
          ? "swept"
          : pin === undefined
            ? b.value
            : `${pinnedLabel(pin)} (pinned)`;
        return <DetailRow key={b.field} label={b.label} value={value} />;
      })}
    </div>
  );
}

export function DetailRow({
  label,
  value,
}: {
  label: string;
  value: string;
}): ReactElement {
  return (
    <div className="flex justify-between gap-4 text-xs">
      <span className="shrink-0 text-muted-foreground">{label}</span>
      <span className="truncate font-medium tabular-nums" title={value}>
        {value}
      </span>
    </div>
  );
}

function SettingsPopover({
  settings,
  variants,
}: {
  settings: BaseSetting[];
  variants: Variant[];
}): ReactElement {
  return (
    <Popover>
      <PopoverTrigger asChild={true}>
        <button
          type="button"
          className="inline-flex items-center gap-1 transition-colors hover:text-foreground"
        >
          View all
          <HugeiconsIcon
            icon={ArrowRight01Icon}
            strokeWidth={1.75}
            className="size-3"
          />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className={cn(DETAILS_POPOVER, "w-80")}>
        <p className="mb-2 text-xs font-semibold">From chat's settings</p>
        <SettingsList settings={settings} variants={variants} />
      </PopoverContent>
    </Popover>
  );
}

const SHOWN_SETTINGS = ["max_seq_length", "cache_type_kv", "n_parallel"];

/** The Run Settings every row shares: the live run's own, or what chat has set right now. */
export function SettingsRows({
  ownModel = true,
}: {
  ownModel?: boolean;
}): ReactElement {
  const config = useBenchmarksStore((s) => s.config);
  const disabled = useBenchmarksStore((s) => s.disabled);
  const live = useBenchmarksStore((s) => s.live);
  const active =
    live?.run.config.variants ??
    config.variants.filter((v) => !disabled.includes(v.label));
  const varied = variedFields(active);
  const pinned = pinnedFields(active);
  const chatSettings = useChatSettings(
    ownModel || !config.tuneModel
      ? null
      : { id: config.tuneModel, variant: config.tuneVariant ?? null },
  );
  const settings = live?.run.base ?? chatSettings;
  const shown = settings.filter((b) => SHOWN_SETTINGS.includes(b.field));
  const session =
    (live?.run.config.promptSet ?? config.promptSet) === SESSION_PROMPT_ID;
  const previewFeatures = useChatSessionFeatures(session && !live);
  const chatFeatures = live ? (live.run.meta.chat ?? null) : previewFeatures;
  return (
    <>
      {shown.map((b) => (
        <MetaRow
          key={b.field}
          label={b.label}
          value={
            varied.has(b.field)
              ? "swept"
              : pinned.has(b.field)
                ? `${pinnedLabel(pinned.get(b.field) ?? "")} (pinned)`
                : b.value
          }
        />
      ))}
      {session && chatFeatures && (
        <MetaRow
          label="Chat"
          value={chatFeaturesShort(chatFeatures)}
          title={chatFeaturesText(chatFeatures)}
        />
      )}
      <MetaRow
        label="Run settings"
        value={<SettingsPopover settings={settings} variants={active} />}
      />
    </>
  );
}

/** The model the next run measures, and whether it is the one chat has loaded. */
function useRunModel(status: InferenceStatusResponse | null) {
  const config = useBenchmarksStore((s) => s.config);
  const disabled = useBenchmarksStore((s) => s.disabled);
  const models = useChatRuntimeStore((s) => s.models);
  const rows = config.variants.filter((v) => !disabled.includes(v.label)).length;
  const tuneModel = config.tuneModel ?? null;
  const ownModel =
    !tuneModel ||
    (tuneModel === status?.active_model &&
      (config.tuneVariant ?? null) === (status?.gguf_variant ?? null));
  const loaded = Boolean(status?.active_model) && status?.is_gguf !== false;
  const modelPath = tuneModel
    ? (models.find((m) => m.id === tuneModel)?.name ?? tuneModel)
    : loaded
      ? status?.active_model
      : null;
  return { config, rows, ownModel, modelPath };
}

export function RunSummary({
  status,
}: {
  status: InferenceStatusResponse | null;
}): ReactElement {
  const { config, rows, ownModel } = useRunModel(status);
  return (
    <>
      <MetaRow
        label="Generations"
        value={rows * (config.warmup + config.repetitions)}
      />
      <SettingsRows ownModel={ownModel} />
    </>
  );
}

export function RunFooter({
  status,
  metadataPending = false,
  metadataError = null,
  onRetryMetadata,
  onRun,
}: {
  status: InferenceStatusResponse | null;
  metadataPending?: boolean;
  metadataError?: string | null;
  onRetryMetadata?: () => void;
  onRun: () => void;
}): ReactElement {
  const { config, rows, ownModel, modelPath } = useRunModel(status);
  const hasModel = Boolean(modelPath);
  const ready = hasModel && rows > 0 && !metadataPending && !metadataError;

  return (
    <>
      {metadataError && (
        <ErrorNote>
          The model's details could not be read, so the rows can't be built:{" "}
          {metadataError}
          {onRetryMetadata && (
            <button
              type="button"
              onClick={onRetryMetadata}
              className="ml-1.5 font-medium underline underline-offset-2 hover:no-underline"
            >
              Try again
            </button>
          )}
        </ErrorNote>
      )}

      <div className="flex flex-col gap-2">
        <Button
          size="lg"
          className={RUN_BUTTON}
          onClick={onRun}
          disabled={!ready}
        >
          <HugeiconsIcon
            icon={Rocket01Icon}
            strokeWidth={1.75}
            className="size-4"
          />
          {!hasModel
            ? "Pick a GGUF first"
            : rows === 0
              ? "Pick a row to compare"
              : config.sweep === "tune"
                ? "Run auto-tune"
                : "Run benchmark"}
        </Button>
        {!ownModel && (
          <p className="truncate text-center text-ui-11p5 text-muted-foreground" title={modelPath ?? undefined}>
            Loads {modelShort(modelPath)} first
          </p>
        )}
      </div>
    </>
  );
}
