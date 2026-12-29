// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import {
  ParamSlider,
  latestModelPick,
  SystemPromptEditorDialog,
  type SystemPromptEditorValue,
  useChatRuntimeStore,
} from "@/features/chat";
import { Edit03Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import {
  readSavedSampling,
  writeSavedSampling,
} from "@/features/chat/api/model-sampling-defaults-api";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import {
  readRecommendedSampling,
  readUnloadedRecommendedSampling,
  statusServesModel,
} from "@/features/chat/api/recommended-sampling";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import { REMEMBERED_MAX_TOKENS_MAX } from "@/features/chat/lib/per-model-params";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import { noteSavedSampling } from "@/features/chat/lib/saved-sampling-models";
import { resolveQwenThinkingParams } from "@/features/chat/utils/qwen-sampling-table";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import type { SavedSampling } from "@/features/chat/lib/sampling-memory";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import { MAX_TOKENS_MIN } from "@/features/chat/presets/preset-policy";
// eslint-disable-next-line no-restricted-imports -- Avoid the chat barrel's React exports.
import {
  DEFAULT_INFERENCE_PARAMS,
  MAX_SAMPLING_SEED,
  type PersistedInferenceParams,
} from "@/features/chat/types/runtime";
import { useT } from "@/i18n";
import { fetchTemplateReasoningSupport } from "../api/templates";
import { toast } from "@/lib/toast";
import { dropFromWindowDraft, setWindowDraft, useWindowDraft, useWindowForm } from "@/stores/window-drafts";
import { useEffect, useId, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";

const SLIDER_LABEL = "w-[calc(132px*var(--ui-space-scale,1))]";
const SLIDER_TRACK = "mr-[calc(16px*var(--ui-space-scale,1))]";

/** Read as "Max": the loaded window. */
const MAX_TOKENS_SLIDER_MAX = 131_072;

type Sampling = Required<SavedSampling>;

const RECOMMENDED: Sampling = {
  temperature: DEFAULT_INFERENCE_PARAMS.temperature,
  topP: DEFAULT_INFERENCE_PARAMS.topP,
  topK: DEFAULT_INFERENCE_PARAMS.topK,
  minP: DEFAULT_INFERENCE_PARAMS.minP,
  repetitionPenalty: DEFAULT_INFERENCE_PARAMS.repetitionPenalty,
  presencePenalty: DEFAULT_INFERENCE_PARAMS.presencePenalty,
};

type SamplingEdits = SavedSampling & { minPMode?: "custom" | "server-default" };
type OtherEdits = { prompt?: string; variables?: string; maxTokens?: number; seed?: string };

const writing = new Map<string, Promise<void>>();

export function ModelGenerationDefaults({
  modelId,
  checkpointIds,
  variant = null,
  registerSave,
  onDirtyChange,
}: {
  variant?: string | null;
  modelId: string;
  /** Chat's memory is keyed by the exact checkpoint: repo id or loaded snapshot path. */
  checkpointIds: readonly string[];
  /** Given, the host's Save saves this section, and the section shows no Save of its own. */
  registerSave?: (save: (() => Promise<void>) | null) => void;
  onDirtyChange?: (dirty: boolean) => void;
}) {
  const t = useT();
  const promptId = useId();
  const seedId = useId();
  const rememberedEntries = useChatRuntimeStore(
    useShallow((state) => checkpointIds.map((id) => state.paramsByModel[id])),
  );
  const pick = (key: keyof PersistedInferenceParams) => latestModelPick(checkpointIds, key);
  const newest = <K extends keyof PersistedInferenceParams>(key: K) => {
    const latest = pick(key);
    if (latest) {
      const value = rememberedEntries[checkpointIds.indexOf(latest.id)]?.[key];
      if (value !== undefined) return value;
    }
    return rememberedEntries.find((entry) => entry?.[key] !== undefined)?.[key];
  };
  const rememberParamsPerModel = useChatRuntimeStore(
    (state) => state.rememberParamsPerModel,
  );
  const setRememberedParamsForModel = useChatRuntimeStore(
    (state) => state.setRememberedParamsForModel,
  );

  // undefined until read: a save before then would null unseen fields.
  const [saved, setSaved] = useState<SavedSampling | null | undefined>();
  const loaded = saved !== undefined;
  const [recommended, setRecommended] = useState<Sampling>(RECOMMENDED);
  const [busy, setBusy] = useState(false);
  const [waiting, setWaiting] = useState(() => writing.has(modelId));
  const samplingEdits = useWindowForm<SamplingEdits>(
    loaded ? `model-sampling:${modelId}` : null,
    () => ({}),
    [],
    () => {
      const baseline = (key: keyof Sampling) => [saved?.[key], pick(key)?.serial];
      const minP = [...baseline("minP"), pick("minPMode")?.serial];
      return {
        temperature: baseline("temperature"),
        topP: baseline("topP"),
        topK: baseline("topK"),
        minP,
        minPMode: minP,
        repetitionPenalty: baseline("repetitionPenalty"),
        presencePenalty: baseline("presencePenalty"),
      };
    },
    "last-edit",
  );
  const { minPMode = null, ...sampling } = samplingEdits.values;
  const setMinPMode = samplingEdits.field("minPMode")[1];
  const otherEdits = useWindowForm<OtherEdits>(
    waiting ? null : `model-defaults:${modelId}`,
    () => ({}),
    [],
    () => ({
      prompt: pick("systemPrompt")?.serial,
      variables: pick("systemVariables")?.serial,
      maxTokens: pick("maxTokens")?.serial,
      seed: pick("seed")?.serial,
    }),
    "last-edit",
  );
  const { prompt = null, variables = null, maxTokens = null, seed = null } = otherEdits.values;
  const setPrompt = otherEdits.field("prompt")[1];
  const [promptEditorOpen, setPromptEditorOpen] = useState(false);
  const promptDraftKey = `model-prompt:${modelId}`;
  const promptEditorDraft =
    useWindowDraft<Partial<SystemPromptEditorValue>>(promptDraftKey);
  // The PUT replaces the whole entry, so a failed read is not "none saved".
  const [readFailed, setReadFailed] = useState(false);
  const [readAttempt, setReadAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setSaved(undefined);
    setReadFailed(false);
    setRecommended(RECOMMENDED);
    const reasoningEnabled = useChatRuntimeStore.getState().reasoningEnabled;
    readRecommendedSampling(modelId, DEFAULT_INFERENCE_PARAMS, resolveQwenThinkingParams)
      .then((read) =>
        checkpointIds.some((id) => statusServesModel(read.status, id)) &&
        (!variant ||
          (read.status.gguf_variant ?? "").toLowerCase() === variant.toLowerCase())
          ? read.recommendFor(reasoningEnabled)
          : fetchTemplateReasoningSupport(modelId, null, controller.signal)
              .catch(() => null)
              .then((supportsReasoning) =>
                readUnloadedRecommendedSampling(
                  modelId,
                  DEFAULT_INFERENCE_PARAMS,
                  resolveQwenThinkingParams,
                  { reasoningEnabled, supportsReasoning, variant },
                  controller.signal,
                ),
              ),
      )
      .then((next) => {
        if (controller.signal.aborted) return;
        setRecommended((current) => {
          const merged = { ...current };
          for (const key of Object.keys(RECOMMENDED) as (keyof Sampling)[]) {
            const v = next[key];
            if (typeof v === "number") merged[key] = v;
          }
          return merged;
        });
      })
      .catch(() => undefined);
    Promise.resolve(writing.get(modelId))
      .then(() => {
        if (!controller.signal.aborted) setWaiting(false);
        return readSavedSampling(modelId, controller.signal);
      })
      .then((value) => {
        if (!controller.signal.aborted) setSaved(value);
      })
      .catch(() => {
        if (!controller.signal.aborted) setReadFailed(true);
      });
    return () => controller.abort();
  }, [modelId, checkpointIds, variant, readAttempt]);

  const value = (key: keyof Sampling): number =>
    sampling[key] ?? saved?.[key] ?? recommended[key];
  const touch = (key: keyof Sampling) => samplingEdits.field(key)[1];
  const customMinP = minPMode
    ? minPMode === "custom"
    : sampling.minP !== undefined || saved?.minP !== undefined;

  const shownPrompt = prompt ?? newest("systemPrompt") ?? "";
  const shownVariables = variables ?? newest("systemVariables") ?? "";
  const rememberedCap =
    newest("maxTokens") ?? DEFAULT_INFERENCE_PARAMS.maxTokens;
  const shownCap = Math.min(maxTokens ?? rememberedCap, MAX_TOKENS_SLIDER_MAX);
  const rememberedSeed = newest("seed") ?? null;
  const shownSeed =
    seed ?? (rememberedSeed === null ? "" : String(rememberedSeed));
  const typedSeed = parseSeed(shownSeed);

  const [editing, setEditing] = useState(false);
  const dirty =
    Object.keys(sampling).length > 0 ||
    prompt !== null ||
    variables !== null ||
    maxTokens !== null ||
    seed !== null ||
    minPMode !== null;
  const hasSaved = Boolean(saved) || rememberedEntries.some((entry) => entry !== undefined);

  const discard = () => {
    samplingEdits.clear();
    otherEdits.clear();
  };

  const track = (write: Promise<void>) => {
    writing.set(modelId, write.finally(() => writing.delete(modelId)));
  };

  const save = async () => {
    if (!loaded || typedSeed === "invalid" || !dirty) return;
    setBusy(true);
    try {
      const { minPMode: mode, ...edits } = samplingEdits.getValues();
      if (Object.keys(edits).length > 0 || mode !== undefined) {
        const nextSampling: SavedSampling = { ...saved, ...edits };
        if (mode === "server-default") nextSampling.minP = undefined;
        await writeSavedSampling(modelId, nextSampling);
        for (const id of checkpointIds) noteSavedSampling(id, nextSampling);
        setSaved(nextSampling);
      }
      const { minPMode, ...sampling } = samplingEdits.getValues();
      const { prompt = null, variables = null, maxTokens = null, seed = null } = otherEdits.getValues();
      const patch: PersistedInferenceParams = { ...sampling };
      if (minPMode === "server-default") {
        delete patch.minP;
        patch.minPMode = "server-default";
      } else if (sampling.minP !== undefined) {
        patch.minPMode = "custom";
      }
      if (prompt !== null) patch.systemPrompt = prompt;
      if (variables !== null) patch.systemVariables = variables;
      if (maxTokens !== null) {
        patch.maxTokens =
          maxTokens >= MAX_TOKENS_SLIDER_MAX
            ? REMEMBERED_MAX_TOKENS_MAX
            : maxTokens;
      }
      if (seed !== null) {
        patch.seed = typedSeed;
      }
      for (const id of checkpointIds) {
        setRememberedParamsForModel(id, patch);
      }
      discard();
      toast.success(t("modelConfigPage.samplingDefaults.savedToast"));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };

  const saveRef = useRef<() => Promise<void>>(async () => {});
  useEffect(() => {
    saveRef.current = () => {
      const write = save();
      track(write);
      return write;
    };
  });
  useEffect(() => {
    if (!registerSave) return;
    registerSave(() => saveRef.current());
    return () => registerSave(null);
  }, [registerSave]);
  const reportDirty = loaded && dirty && typedSeed !== "invalid";
  useEffect(() => {
    onDirtyChange?.(reportDirty);
  }, [onDirtyChange, reportDirty]);
  useEffect(() => () => onDirtyChange?.(false), [onDirtyChange]);

  const resetSampling = async () => {
    setBusy(true);
    try {
      const forgotten = saved ?? null;
      const store = useChatRuntimeStore.getState();
      for (const id of checkpointIds) {
        store.beginForgetRememberedSampling(id);
      }
      await writeSavedSampling(modelId, null);
      for (const id of checkpointIds) noteSavedSampling(id, null);
      await store.hydratePersistedSettings().catch(() => undefined);
      for (const id of checkpointIds) {
        useChatRuntimeStore
          .getState()
          .forgetRememberedSamplingForModel(id, forgotten);
      }
      if (forgotten) {
        const read = await readRecommendedSampling(
          modelId,
          DEFAULT_INFERENCE_PARAMS,
          resolveQwenThinkingParams,
        ).catch(() => null);
        const live = read
          ? checkpointIds.find((id) => statusServesModel(read.status, id))
          : undefined;
        if (read && live) {
          await useChatRuntimeStore
            .getState()
            .returnForgottenSamplingToModel(live, forgotten, read.recommendFor);
        }
      }
      setSaved(null);
      samplingEdits.clear();
      toast.success(t("modelConfigPage.samplingDefaults.resetToast"));
    } catch (error) {
      toast.error(error instanceof Error ? error.message : String(error));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      data-model-generation-defaults=""
      aria-label={t("runSettings.sections.sampling")}
      onFocus={(event) => {
        if (event.target instanceof HTMLInputElement) setEditing(true);
      }}
      onBlur={() => setEditing(false)}
      className="flex flex-col gap-5"
    >
      <p className="text-ui-12 leading-snug text-muted-foreground">
        {t("modelConfigPage.samplingDefaults.description")}
      </p>

      {readFailed ? (
        <div className="flex items-center justify-between gap-3 rounded-md border border-border bg-muted px-3 py-2 text-ui-12 text-muted-foreground">
          <span>{t("modelConfigPage.samplingDefaults.readFailed")}</span>
          <Button
            type="button"
            size="sm"
            variant="outline"
            onClick={() => setReadAttempt((attempt) => attempt + 1)}
          >
            {t("modelConfigPage.samplingDefaults.retry")}
          </Button>
        </div>
      ) : null}

      {rememberParamsPerModel ? null : (
        <p className="rounded-md border border-border bg-muted px-3 py-2 text-ui-12 leading-relaxed text-muted-foreground">
          {t("modelConfigPage.samplingDefaults.rememberOff", { setting: t("settings.chat.rememberParamsPerModel") })}
        </p>
      )}

      <div className="flex items-start gap-3">
        <label
          htmlFor={promptId}
          className={`${SLIDER_LABEL} shrink-0 pt-3 text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg`}
        >
          {t("runSettings.systemPrompt.label")}
        </label>
        <Textarea
          id={promptId}
          rows={2}
          value={shownPrompt}
          disabled={!loaded || busy}
          placeholder={t("runSettings.systemPrompt.placeholder")}
          className="max-h-48 min-h-[calc(3em+1.25rem)] flex-1 overflow-y-auto rounded-lg px-3 py-2.5"
          onChange={(event) => {
            setPrompt(event.target.value);
            dropFromWindowDraft(promptDraftKey, "systemPrompt");
          }}
        />
        <Button
          type="button"
          variant="ghost"
          size="icon"
          disabled={!loaded || busy}
          aria-label={t("runSettings.systemPrompt.edit")}
          title={t("runSettings.systemPrompt.edit")}
          className="mt-0.5 size-9 shrink-0 rounded-full text-muted-foreground hover:text-foreground"
          onClick={() => setPromptEditorOpen(true)}
        >
          <HugeiconsIcon
            icon={Edit03Icon}
            strokeWidth={1.75}
            className="size-4"
          />
        </Button>
      </div>

      <ParamSlider
        inline={true}
        labelClassName={SLIDER_LABEL}
        sliderClassName={SLIDER_TRACK}
        label={t("runSettings.sampling.temperature")}
        value={value("temperature")}
        min={0}
        max={2}
        step={0.01}
        disabled={!loaded || busy}
        onChange={touch("temperature")}
        info={t("runSettings.sampling.temperatureInfo")}
      />
      <ParamSlider
        inline={true}
        labelClassName={SLIDER_LABEL}
        sliderClassName={SLIDER_TRACK}
        label={t("runSettings.sampling.topP")}
        value={value("topP")}
        min={0}
        max={1}
        step={0.01}
        disabled={!loaded || busy}
        onChange={touch("topP")}
        info={t("runSettings.sampling.topPInfo")}
      />
      <ParamSlider
        inline={true}
        labelClassName={SLIDER_LABEL}
        sliderClassName={SLIDER_TRACK}
        label={t("runSettings.sampling.topK")}
        value={value("topK")}
        min={0}
        max={100}
        step={1}
        disabled={!loaded || busy}
        onChange={touch("topK")}
        format={(v) => (v === 0 ? t("runSettings.off") : undefined)}
        info={t("runSettings.sampling.topKInfo")}
      />
      <div className="relative">
        <ParamSlider
          inline={true}
          labelClassName={SLIDER_LABEL}
          sliderClassName={SLIDER_TRACK}
          label={t("runSettings.sampling.minP")}
          value={value("minP")}
          min={0}
          max={1}
          step={0.01}
          disabled={!loaded || busy}
          format={customMinP ? undefined : () => t("modelConfigPage.common.auto")}
          onChange={(next) => {
            setMinPMode("custom");
            touch("minP")(next);
          }}
          info={t("runSettings.sampling.minPInfo")}
        />
        {customMinP ? (
          <button
            type="button"
            disabled={!loaded || busy}
            className="absolute top-full right-0 mt-0.5 text-ui-11 leading-none text-muted-foreground underline-offset-2 hover:text-foreground hover:underline disabled:opacity-50"
            onClick={() => {
              setMinPMode("server-default");
              samplingEdits.field("minP")[1](undefined);
            }}
          >
            {t("modelConfigPage.samplingDefaults.backToAuto")}
          </button>
        ) : null}
      </div>
      <ParamSlider
        inline={true}
        labelClassName={SLIDER_LABEL}
        sliderClassName={SLIDER_TRACK}
        label={t("runSettings.sampling.repetitionPenalty")}
        value={value("repetitionPenalty")}
        min={1}
        max={2}
        step={0.01}
        disabled={!loaded || busy}
        onChange={touch("repetitionPenalty")}
        format={(v) => (v === 1 ? t("runSettings.off") : undefined)}
        info={t("runSettings.sampling.repetitionPenaltyInfo")}
      />
      <ParamSlider
        inline={true}
        labelClassName={SLIDER_LABEL}
        sliderClassName={SLIDER_TRACK}
        label={t("runSettings.sampling.presencePenalty")}
        value={value("presencePenalty")}
        min={0}
        max={2}
        step={0.01}
        disabled={!loaded || busy}
        onChange={touch("presencePenalty")}
        format={(v) => (v === 0 ? t("runSettings.off") : undefined)}
        info={t("runSettings.sampling.presencePenaltyInfo")}
      />
      <ParamSlider
        inline={true}
        labelClassName={SLIDER_LABEL}
        sliderClassName={SLIDER_TRACK}
        label={t("runSettings.sampling.maxTokens")}
        value={shownCap}
        min={MAX_TOKENS_MIN}
        max={MAX_TOKENS_SLIDER_MAX}
        step={64}
        disabled={!loaded || busy}
        onChange={otherEdits.field("maxTokens")[1]}
        format={(v) =>
          v >= MAX_TOKENS_SLIDER_MAX ? t("runSettings.max") : undefined
        }
        info={t("runSettings.sampling.maxTokensInfo")}
      />
      <div className="flex min-h-8 items-center justify-between gap-3">
        <label
          htmlFor={seedId}
          className="text-ui-13 font-medium leading-[1.25] tracking-nav text-nav-fg"
        >
          {t("runSettings.sampling.seed")}
        </label>
        <Input
          id={seedId}
          inputMode="numeric"
          value={shownSeed}
          placeholder={t("runSettings.sampling.seedPlaceholder")}
          disabled={!loaded || busy}
          aria-invalid={typedSeed === "invalid" || undefined}
          className="h-8 w-32 text-right tabular-nums"
          onChange={(event) => otherEdits.field("seed")[1](event.target.value.trim())}
        />
      </div>

      <SystemPromptEditorDialog
        open={promptEditorOpen}
        onOpenChange={setPromptEditorOpen}
        systemPrompt={shownPrompt}
        systemVariables={shownVariables}
        draft={promptEditorDraft}
        onDraftChange={(draft) => setWindowDraft(promptDraftKey, draft)}
        onSave={(value) => {
          setPrompt(value.systemPrompt);
          otherEdits.field("variables")[1](value.systemVariables);
        }}
        title={t("runSettings.systemPrompt.editorTitle")}
        description={t("modelConfigPage.samplingDefaults.editorDescription")}
        helperText={t("modelConfigPage.samplingDefaults.editorHelper")}
      />

      <div className="flex flex-wrap items-center gap-2 border-t border-border pt-4">
        {registerSave ? null : (
          <Button
            type="button"
            size="sm"
            variant="dark"
            className="bg-control-accent text-control-accent-foreground hover:bg-control-accent/85"
            disabled={
              !(loaded && (dirty || editing)) || busy || typedSeed === "invalid"
            }
            onClick={() => track(save())}
          >
            {t("common.save")}
          </Button>
        )}
        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={
            !(loaded && (saved || Object.keys(sampling).length > 0)) || busy
          }
          onClick={() => track(resetSampling())}
        >
          {t("modelConfigPage.samplingDefaults.reset")}
        </Button>
        <div className="ml-auto flex items-center gap-2">
          <p
            aria-live="polite"
            className="text-ui-11 text-muted-foreground data-[state=dirty]:text-amber-600 dark:data-[state=dirty]:text-amber-400"
            data-state={dirty ? "dirty" : undefined}
          >
            {dirty
              ? t("modelConfigPage.saveStatus.unsaved")
              : hasSaved
                ? t("modelConfigPage.saveStatus.savedForModel")
                : t("modelConfigPage.samplingDefaults.usingRecommended")}
          </p>
          {dirty ? (
            <Button
              type="button"
              size="sm"
              variant="ghost"
              disabled={!loaded || busy}
              onClick={discard}
            >
              {t("common.discard")}
            </Button>
          ) : null}
        </div>
      </div>
    </section>
  );
}

function parseSeed(text: string): number | null | "invalid" {
  if (text === "") return null;
  if (!/^\d+$/.test(text)) return "invalid";
  const seed = Number(text);
  return seed <= MAX_SAMPLING_SEED ? seed : "invalid";
}
